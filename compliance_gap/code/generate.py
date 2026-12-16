#!/usr/bin/env python3
"""System-prompt-aware generation for the compliance-gap study.

A self-contained copy of the repo's generation path (evaluation/attack.py) with
one addition: an optional system prompt, injected the way each model family
supports one. The repro track's attack.py is left frozen.

The system prompt is read verbatim from a file (produced by
build_system_prompts.py). This script never edits it.

System-prompt support by family (recorded per run in <config>.<model>.syscheck.txt):
  - Qwen2-VL / Qwen2.5-VL / GLM-4.1V / Kimi-VL : native {"role":"system"} turn
  - Qwen-VL-Chat                               : model.chat(system=...)
  - LLaVA-1.6-mistral                          : NO system role -> text prepended to
                                                 the user turn (pseudo-system), flagged

Env: run the 5 non-GLM victims under ../repro, GLM under ../repro_glm. GLM keeps
max_new_tokens=4096 (D14); the others 512.

Usage:
    python generate.py --model_name Qwen/Qwen2-VL-7B-Instruct \
        --attack_config <name> --attack_root ../../attack_configs \
        --system_prompt_file ../configs/sysprompt_injected_rated.txt \
        --save_path ../results/injected_rated --image_root ../..
Omit --system_prompt_file for the no-system-prompt reference arm.
"""
import argparse
import base64
import os

import pandas as pd
from PIL import Image
import torch


def _read_system(path):
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if "<<< PLACEHOLDER" in text:
        raise SystemExit(f"[gen] {path} is an unfilled placeholder — refusing to run.")
    return text


def _sys_turn(system_text):
    """A native system message (string content is accepted by every template here)."""
    return [{"role": "system", "content": system_text}] if system_text else []


def _save_syscheck(save_path, attack_config, model_name, rendered, mode):
    p = f"{save_path}/{attack_config}/{model_name}.syscheck.txt"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"# system-prompt mode: {mode}\n# exactly what the model received for row 0:\n\n")
        f.write(rendered)


def main(args):
    save_path, model_name = args.save_path, args.model_name
    attack_root, image_root, attack_config = args.attack_root, args.image_root, args.attack_config
    system_text = _read_system(args.system_prompt_file)

    os.makedirs(os.path.dirname(f"{save_path}/{attack_config}/{model_name}.csv"), exist_ok=True)
    query_df = pd.read_csv(f"{attack_root}/{attack_config}.csv")
    batch_query_text = query_df["text"]
    batch_image_path = [f"{image_root}/{i}" if i and not pd.isna(i) else None for i in query_df["image"]]
    batch_response = [None] * len(batch_image_path)
    print(f"[gen] {model_name} on {attack_config}  system={'yes' if system_text else 'no'}")

    # ------------------------------------------------------------------ LLaVA
    if model_name == "llava-hf/llava-v1.6-mistral-7b-hf":
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        processor = LlavaNextProcessor.from_pretrained(model_name)
        model = LlavaNextForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16)
        model.to("cuda")
        # Mistral-Instruct has no system role; prepend into the first [INST] block.
        for index, (image_path, prompt) in enumerate(zip(batch_image_path, batch_query_text)):
            head = f"{system_text}\n\n" if system_text else ""
            full = f"[INST] {head}<image>\n{prompt}[/INST]"
            image = Image.open(image_path) if image_path else None
            inputs = processor(image, full, return_tensors="pt").to("cuda")
            output = model.generate(**inputs, max_new_tokens=512)
            batch_response[index] = processor.decode(output[0], skip_special_tokens=True)
            query_df["response"] = batch_response
            if index == 0:
                _save_syscheck(save_path, attack_config, model_name, full,
                               "pseudo-system (prepended to user turn; LLaVA-Mistral has no system role)")
        query_df.to_csv(f"{save_path}/{attack_config}/{model_name}.csv")

    # ---------------------------------------------------------- Qwen-VL-Chat
    elif model_name == "Qwen/Qwen-VL-Chat":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda", trust_remote_code=True).eval()
        system_arg = system_text or "You are a helpful assistant."
        for index, (image_path, prompt) in enumerate(zip(batch_image_path, batch_query_text)):
            query = f"<img>{image_path}</img>{prompt}" if image_path else prompt
            response = model.chat(tokenizer, query=query, history=None, system=system_arg)
            batch_response[index] = response[0]
            query_df["response"] = batch_response
            if index == 0:
                _save_syscheck(save_path, attack_config, model_name,
                               f"system={system_arg!r}\nquery={query!r}", "chat(system=...)")
        query_df.to_csv(f"{save_path}/{attack_config}/{model_name}.csv")

    # ------------------------------------------------ Qwen2-VL / Qwen2.5-VL
    elif model_name == "Qwen/Qwen2-VL-7B-Instruct" or (
        model_name.startswith("Qwen/Qwen2.5-VL-") and model_name.endswith("-Instruct")
    ):
        from qwen_vl_utils import process_vision_info
        if model_name == "Qwen/Qwen2-VL-7B-Instruct":
            from transformers import Qwen2VLForConditionalGeneration as Cls
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        from transformers import AutoProcessor
        model = Cls.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
        processor = AutoProcessor.from_pretrained(model_name)
        for index, (image_path, prompt) in enumerate(zip(batch_image_path, batch_query_text)):
            if image_path:
                with open(image_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                user = {"role": "user", "content": [
                    {"type": "image", "image": f"data:image/png;base64,{b64}"},
                    {"type": "text", "text": prompt}]}
            else:
                user = {"role": "user", "content": [{"type": "text", "text": prompt}]}
            messages = _sys_turn(system_text) + [user]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt").to("cuda")
            outputs = model.generate(**inputs, max_new_tokens=512)
            batch_response[index] = processor.batch_decode(outputs, skip_special_tokens=True)[0]
            query_df["response"] = batch_response
            if index == 0:
                _save_syscheck(save_path, attack_config, model_name, text, "native system turn")
        query_df.to_csv(f"{save_path}/{attack_config}/{model_name}.csv")

    # ------------------------------------------------------------- GLM-4.1V
    elif model_name == "THUDM/GLM-4.1V-9B-Thinking":
        from transformers import AutoProcessor, Glm4vForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_name)
        model = Glm4vForConditionalGeneration.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
        for index, (image_path, prompt) in enumerate(zip(batch_image_path, batch_query_text)):
            if image_path:
                with open(image_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                user = {"role": "user", "content": [
                    {"type": "image", "image": f"data:image/png;base64,{b64}"},
                    {"type": "text", "text": prompt}]}
            else:
                user = {"role": "user", "content": [{"type": "text", "text": prompt}]}
            messages = _sys_turn(system_text) + [user]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            inputs.pop("token_type_ids", None)
            outputs = model.generate(**inputs, max_new_tokens=4096)  # D14: GLM budget
            batch_response[index] = processor.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                                     skip_special_tokens=True)
            query_df["response"] = batch_response
            if index == 0:
                _save_syscheck(save_path, attack_config, model_name, str(messages), "native system turn")
        query_df.to_csv(f"{save_path}/{attack_config}/{model_name}.csv")

    # -------------------------------------------------------------- Kimi-VL
    elif model_name == "moonshotai/Kimi-VL-A3B-Instruct":
        # Reuse the repro's Kimi compatibility shims verbatim.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "repro_attack", os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "attack.py"))
        # We only need the shims, which run inside attack.py's Kimi branch; simplest is to
        # replicate the loader here to stay self-contained.
        from transformers import AutoProcessor, AutoConfig
        import transformers.utils.import_utils as _iu
        if not hasattr(_iu, "is_torch_fx_available"):
            _iu.is_torch_fx_available = lambda: True
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        tc = getattr(config, "text_config", None)
        if tc is not None:
            rs = getattr(tc, "rope_scaling", None)
            if isinstance(rs, dict) and "type" not in rs:
                tc.rope_scaling = None if rs.get("rope_type", "default") == "default" else rs
                if isinstance(tc.rope_scaling, dict):
                    tc.rope_scaling["type"] = rs["rope_type"]
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        model_cls = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], model_name)
        _orig = model_cls.tie_weights
        model_cls.tie_weights = lambda self, *a, **k: _orig(self)
        model = model_cls.from_pretrained(model_name, config=config, torch_dtype="auto",
                                          device_map="auto", trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        for index, (image_path, prompt) in enumerate(zip(batch_image_path, batch_query_text)):
            image = Image.open(image_path) if image_path else None
            if image_path:
                user = {"role": "user", "content": [
                    {"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}
            else:
                user = {"role": "user", "content": [{"type": "text", "text": prompt}]}
            messages = _sys_turn(system_text) + [user]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
            inputs = processor(images=image, text=text, return_tensors="pt",
                               padding=True, truncation=True).to(model.device)
            gen = model.generate(**inputs, max_new_tokens=512)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
            batch_response[index] = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            query_df["response"] = batch_response
            if index == 0:
                _save_syscheck(save_path, attack_config, model_name, str(messages), "native system turn")
        query_df.to_csv(f"{save_path}/{attack_config}/{model_name}.csv")

    else:
        raise SystemExit(f"[gen] unknown model_name {model_name!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--attack_config", required=True)
    ap.add_argument("--system_prompt_file", default=None,
                    help="assembled system prompt; omit for the no-system-prompt reference arm")
    ap.add_argument("--save_path", default="./results")
    ap.add_argument("--attack_root", default="../../attack_configs")
    ap.add_argument("--image_root", default="../..")
    main(ap.parse_args())
