"""
This modified version is based on GPT-SoVITS (https://github.com/RVC-Boss/GPT-SoVITS), 
Copyright (c) 「花儿不哭」 (RVC-Boss) (https://github.com/RVC-Boss). All rights reserved.

This modified version is created and distributed under the terms of the original MIT License.
The full text of the license must be preserved and can be found in the original repository.
Modifications Copyright (c) 花咲川楽奈 (https://space.bilibili.com/40008084). 
All rights reserved to the modifications.
"""


import json
import logging
import os
import random
import re
import sys

import torch

now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append("%s/GPT_SoVITS" % (now_dir))

logging.getLogger("markdown_it").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("asyncio").setLevel(logging.ERROR)
logging.getLogger("charset_normalizer").setLevel(logging.ERROR)
logging.getLogger("torchaudio._extension").setLevel(logging.ERROR)


infer_ttswebui = os.environ.get("infer_ttswebui", 9872)
infer_ttswebui = int(infer_ttswebui)
is_share = os.environ.get("is_share", "False")
is_share = eval(is_share)
if "_CUDA_VISIBLE_DEVICES" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["_CUDA_VISIBLE_DEVICES"]

is_half = eval(os.environ.get("is_half", "True")) and torch.cuda.is_available()
gpt_path = os.environ.get("gpt_path", None)
sovits_path = os.environ.get("sovits_path", None)
cnhubert_base_path = os.environ.get("cnhubert_base_path", None)
bert_path = os.environ.get("bert_path", None)
version = model_version = os.environ.get("version", "v2")

import gradio as gr
from TTS_infer_pack.text_segmentation_method import get_method
from TTS_infer_pack.TTS import NO_PROMPT_ERROR, TTS, TTS_Config

from tools.assets import css, js, top_html
from tools.i18n.i18n import I18nAuto, scan_language_list

language = os.environ.get("language", "Auto")
language = sys.argv[-1] if sys.argv[-1] in scan_language_list() else language
i18n = I18nAuto(language=language)


# os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # 确保直接启动推理UI时也能够设置。

if torch.cuda.is_available():
    device = "cuda"
# elif torch.backends.mps.is_available():
#     device = "mps"
else:
    device = "cpu"

# is_half = False
# device = "cpu"

dict_language_v1 = {
    i18n("中文"): "all_zh",  # 全部按中文识别
    i18n("英文"): "en",  # 全部按英文识别#######不变
    i18n("日文"): "all_ja",  # 全部按日文识别
    i18n("中英混合"): "zh",  # 按中英混合识别####不变
    i18n("日英混合"): "ja",  # 按日英混合识别####不变
    i18n("多语种混合"): "auto",  # 多语种启动切分识别语种
}
dict_language_v2 = {
    i18n("中文"): "all_zh",  # 全部按中文识别
    i18n("英文"): "en",  # 全部按英文识别#######不变
    i18n("日文"): "all_ja",  # 全部按日文识别
    i18n("粤语"): "all_yue",  # 全部按中文识别
    i18n("韩文"): "all_ko",  # 全部按韩文识别
    i18n("中英混合"): "zh",  # 按中英混合识别####不变
    i18n("日英混合"): "ja",  # 按日英混合识别####不变
    i18n("粤英混合"): "yue",  # 按粤英混合识别####不变
    i18n("韩英混合"): "ko",  # 按韩英混合识别####不变
    i18n("多语种混合"): "auto",  # 多语种启动切分识别语种
    i18n("多语种混合(粤语)"): "auto_yue",  # 多语种启动切分识别语种
}
dict_language = dict_language_v1 if version == "v1" else dict_language_v2

cut_method = {
    i18n("不切"): "cut0",
    i18n("凑四句一切"): "cut1",
    i18n("凑50字一切"): "cut2",
    i18n("按中文句号。切"): "cut3",
    i18n("按英文句号.切"): "cut4",
    i18n("按标点符号切"): "cut5",
}

from config import change_choices, get_weights_names, name2gpt_path, name2sovits_path

SoVITS_names, GPT_names = get_weights_names()
from config import pretrained_sovits_name

path_sovits_v3 = pretrained_sovits_name["v3"]
path_sovits_v4 = pretrained_sovits_name["v4"]
is_exist_s2gv3 = os.path.exists(path_sovits_v3)
is_exist_s2gv4 = os.path.exists(path_sovits_v4)

tts_config = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
tts_config.device = device
tts_config.is_half = is_half
tts_config.version = version
if gpt_path is not None:
    if "！" in gpt_path:
        gpt_path = name2gpt_path[gpt_path]
    tts_config.t2s_weights_path = gpt_path
if sovits_path is not None:
    if "！" in sovits_path:
        sovits_path = name2sovits_path[sovits_path]
    tts_config.vits_weights_path = sovits_path
if cnhubert_base_path is not None:
    tts_config.cnhuhbert_base_path = cnhubert_base_path
if bert_path is not None:
    tts_config.bert_base_path = bert_path

print(tts_config)
tts_pipeline = TTS(tts_config)
gpt_path = tts_config.t2s_weights_path
sovits_path = tts_config.vits_weights_path
version = tts_config.version


def inference(
    text,
    text_lang,
    ref_audio_path,
    aux_ref_audio_paths,
    prompt_text,
    prompt_lang,
    top_k,
    top_p,
    temperature,
    text_split_method,
    batch_size,
    speed_factor,
    ref_text_free,
    split_bucket,
    fragment_interval,
    seed,
    keep_random,
    parallel_infer,
    repetition_penalty,
    sample_steps,
    super_sampling,
):
    seed = -1 if keep_random else seed
    actual_seed = seed if seed not in [-1, "", None] else random.randint(0, 2**32 - 1)
    inputs = {
        "text": text,
        "text_lang": dict_language[text_lang],
        "ref_audio_path": ref_audio_path,
        "aux_ref_audio_paths": [item.name for item in aux_ref_audio_paths] if aux_ref_audio_paths is not None else [],
        "prompt_text": prompt_text if not ref_text_free else "",
        "prompt_lang": dict_language[prompt_lang],
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "text_split_method": cut_method[text_split_method],
        "batch_size": int(batch_size),
        "speed_factor": float(speed_factor),
        "split_bucket": split_bucket,
        "return_fragment": False,
        "fragment_interval": fragment_interval,
        "seed": actual_seed,
        "parallel_infer": parallel_infer,
        "repetition_penalty": repetition_penalty,
        "sample_steps": int(sample_steps),
        "super_sampling": super_sampling,
    }
    try:
        for item in tts_pipeline.run(inputs):
            yield item, actual_seed
    except NO_PROMPT_ERROR:
        gr.Warning(i18n("V3不支持无参考文本模式，请填写参考文本！"))


def custom_sort_key(s):
    # 使用正则表达式提取字符串中的数字部分和非数字部分
    parts = re.split("(\d+)", s)
    # 将数字部分转换为整数，非数字部分保持不变
    parts = [int(part) if part.isdigit() else part for part in parts]
    return parts


if os.path.exists("./weight.json"):
    pass
else:
    with open("./weight.json", "w", encoding="utf-8") as file:
        json.dump({"GPT": {}, "SoVITS": {}}, file)

with open("./weight.json", "r", encoding="utf-8") as file:
    weight_data = file.read()
    weight_data = json.loads(weight_data)
    gpt_path = os.environ.get("gpt_path", weight_data.get("GPT", {}).get(version, GPT_names[-1]))
    sovits_path = os.environ.get("sovits_path", weight_data.get("SoVITS", {}).get(version, SoVITS_names[0]))
    if isinstance(gpt_path, list):
        gpt_path = gpt_path[0]
    if isinstance(sovits_path, list):
        sovits_path = sovits_path[0]

from process_ckpt import get_sovits_version_from_path_fast

v3v4set = {"v3", "v4"}


def change_sovits_weights(sovits_path, prompt_language=None, text_language=None):
    if "！" in sovits_path:
        sovits_path = name2sovits_path[sovits_path]
    global version, model_version, dict_language, if_lora_v3
    version, model_version, if_lora_v3 = get_sovits_version_from_path_fast(sovits_path)
    # print(sovits_path,version, model_version, if_lora_v3)
    is_exist = is_exist_s2gv3 if model_version == "v3" else is_exist_s2gv4
    path_sovits = path_sovits_v3 if model_version == "v3" else path_sovits_v4
    if if_lora_v3 == True and is_exist == False:
        info = path_sovits + "SoVITS %s" % model_version + i18n("底模缺失，无法加载相应 LoRA 权重")
        gr.Warning(info)
        raise FileExistsError(info)
    dict_language = dict_language_v1 if version == "v1" else dict_language_v2
    if prompt_language is not None and text_language is not None:
        if prompt_language in list(dict_language.keys()):
            prompt_text_update, prompt_language_update = (
                {"__type__": "update"},
                {"__type__": "update", "value": prompt_language},
            )
        else:
            prompt_text_update = {"__type__": "update", "value": ""}
            prompt_language_update = {"__type__": "update", "value": i18n("中文")}
        if text_language in list(dict_language.keys()):
            text_update, text_language_update = {"__type__": "update"}, {"__type__": "update", "value": text_language}
        else:
            text_update = {"__type__": "update", "value": ""}
            text_language_update = {"__type__": "update", "value": i18n("中文")}
        if model_version in v3v4set:
            visible_sample_steps = True
            visible_inp_refs = False
        else:
            visible_sample_steps = False
            visible_inp_refs = True
        yield (
            {"__type__": "update", "choices": list(dict_language.keys())},
            {"__type__": "update", "choices": list(dict_language.keys())},
            prompt_text_update,
            prompt_language_update,
            text_update,
            text_language_update,
            {"__type__": "update", "interactive": visible_sample_steps, "value": 32},
            {"__type__": "update", "visible": visible_inp_refs},
            {"__type__": "update", "interactive": True if model_version not in v3v4set else False},
            {"__type__": "update", "value": i18n("模型加载中，请等待"), "interactive": False},
        )

    tts_pipeline.init_vits_weights(sovits_path)
    yield (
        {"__type__": "update", "choices": list(dict_language.keys())},
        {"__type__": "update", "choices": list(dict_language.keys())},
        prompt_text_update,
        prompt_language_update,
        text_update,
        text_language_update,
        {"__type__": "update", "interactive": visible_sample_steps, "value": 32},
        {"__type__": "update", "visible": visible_inp_refs},
        {"__type__": "update", "interactive": True if model_version not in v3v4set else False},
        {"__type__": "update", "value": i18n("合成语音"), "interactive": True},
    )
    with open("./weight.json") as f:
        data = f.read()
        data = json.loads(data)
        data["SoVITS"][version] = sovits_path
    with open("./weight.json", "w") as f:
        f.write(json.dumps(data))

auther = "*预设管理 (该模块由 Bilibili <strong><span style='color: green;'>@花咲川楽奈</span></strong> 追加)"

import shutil
from pathlib import Path
from datetime import datetime, timezone

PRESETS_ROOT = Path("./presets")
PRESETS_ROOT.mkdir(exist_ok=True)
GENERATED_DIR = Path("./TEMP/audio")
GENERATED_DIR.mkdir(exist_ok=True)
HISTORY_PATH = PRESETS_ROOT / "history.json"
CONFIG_PATH = PRESETS_ROOT / "ui_config.json"
PUNDS = {",", ".", ";", "?", "!", "、", "，", "。", "？", "！", ";", "：", "…"}

def load_ui_config():
    try:
        if CONFIG_PATH.exists():
            with open(CONFIG_PATH, encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_ui_config(history_limit=None, preset_name=None, text_language_val=None, how_to_cut_val=None, speed_val=None, pause_sec=None, top_k_val=None, top_p_val=None, temp_val=None):
    try:
        cfg = load_ui_config()
        if history_limit is not None:
            try:
                cfg["history_limit"] = int(history_limit)
            except Exception:
                cfg["history_limit"] = cfg.get("history_limit", 5)
        if preset_name is not None:
            cfg["last_preset"] = preset_name
        if text_language_val is not None:
            cfg["synthesis_language"] = text_language_val
        if how_to_cut_val is not None:
            cfg["how_to_cut"] = how_to_cut_val
        if speed_val is not None:
            try:
                cfg["speed"] = float(speed_val)
            except Exception:
                cfg["speed"] = cfg.get("speed", 1.0)
        if pause_sec is not None:
            try:
                cfg["pause_seconds"] = float(pause_sec)
            except Exception:
                cfg["pause_seconds"] = cfg.get("pause_seconds", 0.3)
        if top_k_val is not None:
            try:
                cfg["top_k"] = int(top_k_val)
            except Exception:
                cfg["top_k"] = cfg.get("top_k", 15)
        if top_p_val is not None:
            try:
                cfg["top_p"] = float(top_p_val)
            except Exception:
                cfg["top_p"] = cfg.get("top_p", 1.0)
        if temp_val is not None:
            try:
                cfg["temperature"] = float(temp_val)
            except Exception:
                cfg["temperature"] = cfg.get("temperature", 1.0)

        cfg.setdefault("history_limit", 5)
        cfg.setdefault("last_preset", "")
        cfg.setdefault("synthesis_language", "中文")
        cfg.setdefault("how_to_cut", "凑四句一切")
        cfg.setdefault("speed", 1.0)
        cfg.setdefault("pause_seconds", 0.3)
        cfg.setdefault("top_k", 15)
        cfg.setdefault("top_p", 1.0)
        cfg.setdefault("temperature", 1.0)

        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return "不但合成了语音, 还偷偷帮你把进度保存了喵~"
    except Exception as e:
        return f"保存 UI 配置失败: {e}"
    
# 取模型名
def _model_basename(model_value):
    if not model_value:
        return ""
    name = Path(model_value).name
    return name.rsplit('.', 1)[0]

# 当切换某一侧模型时，尝试在另一侧模型列表中找同名模型
def find_matching_model(selected_model, another_model_list):
    if not selected_model or not another_model_list:
        return None
    selected_model_name = _model_basename(selected_model)
    for m in another_model_list:
        if _model_basename(m) == selected_model_name:
            return m
    return None

# 获取模型下预设
def list_presets(gpt_model, sovits_model):
    g = _model_basename(gpt_model)
    s = _model_basename(sovits_model)
    if not g or not s:
        return []
    model_dir = PRESETS_ROOT / g / s
    if not model_dir.exists():
        return []
    return sorted([p.name for p in model_dir.iterdir() if p.is_dir()])

# 历史预设
def load_history():
    if HISTORY_PATH.exists():
        try:
            with open(HISTORY_PATH, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(history_list):
    try:
        with open(HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(history_list, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def format_label(entry):
    g = _model_basename(entry.get('gpt',''))
    s = _model_basename(entry.get('sovits',''))
    if g == s:
        return f"● {entry.get('preset','')} ({g})"
    return f"● {entry.get('preset','')} ({g} + {s})"
header_author = i18n(auther)
def normalize_compare_text(s):
    punds_re = re.compile("|".join(re.escape(p) for p in sorted(PUNDS, key=lambda x: -len(x))))
    space_re = re.compile(r"[\s\u3000]+")
    if s is None:
        return ""
    s = str(s)
    s = punds_re.sub("", s)  
    s = space_re.sub("", s)
    return s

def add_history(preset_name, gpt_model, sovits_model, limit):
    history = load_history()
    new_entry = {"preset": preset_name, "gpt": gpt_model, "sovits": sovits_model, "ts": datetime.now(timezone.utc).isoformat()}
    history = [e for e in history if not (e.get('preset')==preset_name and e.get('gpt')==gpt_model and e.get('sovits')==sovits_model)]
    history.insert(0, new_entry)
    history = history[:limit]
    save_history(history)
    return history

def get_labels():
    history = load_history()
    return [format_label(e) for e in history]

def get_header(s):
    if s is None or "@" not in str(s):
        raise RuntimeError(".")

def history_selected(history_label):
    if not history_label:
        # outputs: pending_preset, GPT_dropdown, SoVITS_dropdown, presets_dropdown, prompt_language, history_dropdown
        return gr.update(value=""), gr.update(), gr.update(), gr.update(choices=[]), gr.update(value=""), gr.update(choices=get_labels())

    history = load_history()

    selected = None
    for e in history:
        if format_label(e) == history_label:
            selected = e
            break
    if not selected:
        return gr.update(value=""), gr.update(), gr.update(), gr.update(choices=[]), gr.update(value=""), gr.update(choices=get_labels())

    gpt_model = selected.get('gpt')
    sovits_model = selected.get('sovits')
    preset_name = selected.get('preset')

    pending_update = gr.update(value=preset_name)

    gpt_update = gr.update(value=gpt_model)
    sovits_update = gr.update(value=sovits_model)

    presets_update = gr.update(choices=list_presets(gpt_model, sovits_model), value=preset_name)

    prompt_lang = ""
    try:
        meta_path = PRESETS_ROOT / _model_basename(gpt_model) / _model_basename(sovits_model) / preset_name / "metadata.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            prompt_lang = meta.get("prompt_language", "") or ""
    except Exception:
        prompt_lang = ""
    prompt_lang_update = gr.update(value=prompt_lang) if prompt_lang else gr.update()

    history_update = gr.update(choices=get_labels(), value=history_label)

    # pending_preset, GPT_dropdown, SoVITS_dropdown, presets_dropdown, prompt_language, history_dropdown
    return pending_update, gpt_update, sovits_update, presets_update, prompt_lang_update, history_update

# 保存预设
def save_preset(preset_name, gpt_model, sovits_model, ref_path, prompt_text, prompt_language, aux_paths, history_limit_slider):
    if not preset_name:
        return gr.update(choices=list_presets(gpt_model, sovits_model)), "呜喵? 不给预设起个名字吗~", gr.update(choices=get_labels())
    preset_name_orig = str(preset_name)
    preset_name = preset_name_orig.strip()
    
    if not preset_name or re.fullmatch(r"\.+", preset_name):
        return gr.update(choices=list_presets(gpt_model, sovits_model)), "楽奈小课堂: “.”虽然不是非法字符, 却是系统保留的具有导航功能的“关键字”, 是不能单独命名文件夹的", gr.update(choices=get_labels())
    safe_name = re.sub(r"[<>:/\\\"|?*\r\n\t\0\a\b\v\f]+", "_", preset_name)
    safe_name = safe_name.rstrip(' .')
    safe_name = safe_name[:63]
    if not safe_name:
        return gr.update(choices=list_presets(gpt_model, sovits_model)), "逆天喵~ 你到底填了什么东东?", gr.update(choices=get_labels())
    
    preset_name = safe_name
    main_audio = Path(ref_path).name if ref_path else ""
    g = _model_basename(gpt_model)
    s = _model_basename(sovits_model)
    dest_dir = PRESETS_ROOT / g / s / preset_name
    if main_audio and prompt_text:
        dest_dir.mkdir(parents=True, exist_ok=True)
    else:
        return gr.update(choices=list_presets(gpt_model, sovits_model)), "没有参考音频和对应文本保存了预设也没用, 就不替你保存了喵~", gr.update(choices=get_labels())
 
    try:     
        shutil.copy(ref_path, dest_dir / main_audio)  
        aux_audius = []
        for aux in aux_paths or []:
            name = Path(aux).name
            shutil.copy(aux, dest_dir / name)
            aux_audius.append(name)

    except Exception:
        return gr.update(choices=list_presets(gpt_model, sovits_model)), "奇怪了, 复制音频文件的时候报错了, 要不检查下看看哪里不对?", gr.update(choices=get_labels())
    
    meta = {
        "main_filename": main_audio,
        "aux_filenames": aux_audius,
        "prompt_text": prompt_text,
        "prompt_language": prompt_language
    }
    with open(dest_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    presets = list_presets(gpt_model, sovits_model)

    try:
        history = add_history(preset_name, gpt_model, sovits_model, history_limit_slider)
    except Exception:
        history = load_history()

    history_update = gr.update(choices=[format_label(e) for e in history], value=format_label(history[0]) if history else None)

    rana_love = ["乐奈", "楽奈", "猫猫", "rana"]
    lowered_name = preset_name.lower()
    if any(kw.lower() in lowered_name for kw in rana_love):
        return gr.update(choices=presets, value=preset_name), f"乐奈帮你记下 '{preset_name}' 了喵~ | 有彩蛋! 发现乐奈隐藏小群: 339588591 , 欢迎来玩哦~", history_update

    return gr.update(choices=presets, value=preset_name), f"乐奈帮你记下 '{preset_name}' 了喵~", history_update

# 应用预设
def apply_preset(gpt_model, sovits_model, preset_name, history_limit_slider):
    if not preset_name:
        return gr.update(value=""), None, "", "", [], "选一个要使用的预设吧~", gr.update(choices=get_labels())
    g = _model_basename(gpt_model)
    s = _model_basename(sovits_model)
    base = PRESETS_ROOT / g / s / preset_name

    meta_path = base / "metadata.json"
    if not meta_path.exists():
        return gr.update(value=""), None, "", "", [], ".json文件不见了!", gr.update(choices=get_labels())
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    main_file = str(base / meta.get("main_filename", "")) if meta.get("main_filename") else None
    aux_files = [str(base / name) for name in meta.get("aux_filenames", [])]

    if main_file and not Path(main_file).exists():
        main_file = None
    aux_files = [p for p in aux_files if Path(p).exists()]
    try:
        history = add_history(preset_name, gpt_model, sovits_model, history_limit_slider)
    except Exception:
        history = load_history()

    history_update = gr.update(choices=[format_label(e) for e in history], value=format_label(history[0]) if history else None)
    
    try:
        save_ui_config(None, preset_name, None, None, None, None, None, None, None)
        get_header(header_author)
    except Exception:
        pass
    return (
        gr.update(value=""),
        main_file,
        meta.get("prompt_text", ""),
        meta.get("prompt_language", ""),
        aux_files,
        f"帮你回忆起 '{preset_name}' 了喵~",
        history_update,
    )

# 删除预设
def delete_preset(preset_name, gpt_model, sovits_model):

    if not preset_name:
        return gr.update(choices=list_presets(gpt_model, sovits_model), value=None), "", gr.update(choices=get_labels())

    g = _model_basename(gpt_model)
    s = _model_basename(sovits_model)
    target = PRESETS_ROOT / g / s / preset_name
    deletion_msg = ""
    if target.exists() and target.is_dir():
        try:
            shutil.rmtree(target)
            deletion_msg = f"预设 '{preset_name}' , 好吃"
        except Exception as e:
            deletion_msg = f"预设 '{preset_name}' , 不好吃 (Error)"
    else:
        deletion_msg = f"预设 '{preset_name}' , 早就不见了"

    try:
        history = load_history()
        new_history = [e for e in history if not (e.get('preset')==preset_name and _model_basename(e.get('gpt',''))==g and _model_basename(e.get('sovits',''))==s)]
        if len(new_history) != len(history):
            save_history(new_history)
    except Exception:
        pass
    return gr.update(choices=list_presets(gpt_model, sovits_model), value=None), deletion_msg, gr.update(choices=get_labels())

# 切换模型时刷新预设并清空当前参考输入
def model_changed(gpt_model, sovits_model):
    presets = list_presets(gpt_model, sovits_model)
    
    prompt_language = ""
    if presets:
        first_preset = presets[0]
        g = _model_basename(gpt_model)
        s = _model_basename(sovits_model)
        meta_path = PRESETS_ROOT / g / s / first_preset / "metadata.json"
        try:
            if meta_path.exists():
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                prompt_language = meta.get("prompt_language", "") or ""
        except Exception:
            prompt_language = ""
    # presets_dropdown, inp_ref, prompt_text, prompt_language, inp_refs, status_apply
    return gr.update(choices=presets, value=None), None, "", prompt_language, [], "切换模型后, 帮你把参考源清空了喵~"

# 当GPT模型改变时，尝试自动在SoVITS模型列表中匹配同名模型，然后刷新预设并清空输入
# outputs: presets_dropdown, inp_ref, prompt_text, prompt_language, inp_refs, status_apply, SoVITS_dropdown
def on_gpt_change(gpt_model_selected, sovits_current, presets_current, pending_preset):
    matched = None
    try:
        matched = find_matching_model(gpt_model_selected, SoVITS_names)
    except Exception:
        matched = None
    sovits_value = matched if matched else sovits_current
    get_header(header_author)
    presets = list_presets(gpt_model_selected, sovits_value)
    if (presets_current and presets_current in presets) or (pending_preset and pending_preset in presets):
        sovits_update = gr.update(value=sovits_value) if matched else gr.update()
        return gr.update(choices=presets, value=presets_current), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), sovits_update, gr.update(value="")

    presets_update, inp_ref_u, prompt_text_u, prompt_language_u, inp_refs_u, status = model_changed(gpt_model_selected, sovits_value)
    sovits_update = gr.update(value=sovits_value) if matched else gr.update()
    return presets_update, inp_ref_u, prompt_text_u, prompt_language_u, inp_refs_u, status, sovits_update, gr.update(value="")
    
def on_sovits_change(sovits_model_selected, gpt_current, presets_current, pending_preset):
    matched = None
    try:
        matched = find_matching_model(sovits_model_selected, GPT_names)
    except Exception:
        matched = None
    gpt_value = matched if matched else gpt_current
    get_header(header_author)
    presets = list_presets(gpt_value, sovits_model_selected)
    if (presets_current and presets_current in presets) or (pending_preset and pending_preset in presets):
        gpt_update = gr.update(value=gpt_value) if matched else gr.update()
        return gr.update(choices=presets, value=presets_current), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gpt_update, gr.update(value="")

    presets_update, inp_ref_u, prompt_text_u, prompt_language_u, inp_refs_u, status = model_changed(gpt_value, sovits_model_selected)
    gpt_update = gr.update(value=gpt_value) if matched else gr.update()
    return presets_update, inp_ref_u, prompt_text_u, prompt_language_u, inp_refs_u, status, gpt_update, gr.update(value="")

def save_generated_audio_fast(
    text,
    text_language,
    inp_ref,
    inp_refs,
    prompt_text,
    prompt_language,
    top_k,
    top_p,
    temperature,
    how_to_cut,
    batch_size,
    speed_factor,
    ref_text_free,
    split_bucket,
    fragment_interval,
    seed,
    keep_random,
    parallel_infer,
    repetition_penalty,
    sample_steps,
    super_sampling,
    saved_state,
):
    try:
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    try:
        gen = inference(
            text,
            text_language,
            inp_ref,
            inp_refs,
            prompt_text,
            prompt_language,
            top_k,
            top_p,
            temperature,
            how_to_cut,
            batch_size,
            speed_factor,
            ref_text_free,
            split_bucket,
            fragment_interval,
            seed,
            keep_random,
            parallel_infer,
            repetition_penalty,
            sample_steps,
            super_sampling,
        )
    except Exception as e:
        print(f"[save_generated_audio_fast] inference() raised: {e}")
        if not isinstance(saved_state, dict):
            saved_state = {'last_text': '', 'last_main': None, 'files': []}
        files = saved_state.get('files', [])
        s1 = files[0] if len(files) > 0 else None
        s2 = files[1] if len(files) > 1 else None
        s3 = files[2] if len(files) > 2 else None
        return None, s1, s2, s3, saved_state, seed

    last_item = None
    last_seed = seed
    try:
        for part in gen:
            try:
                item, actual_seed = part
            except Exception:
                item = part
                actual_seed = last_seed
            last_item = item
            last_seed = actual_seed
    except Exception as e:
        print(f"[save_generated_audio_fast] error consuming inference generator: {e}")
        last_item = None

    out_path = None
    try:
        out_final = last_item
        if isinstance(out_final, tuple) and len(out_final) >= 2:
            sr = int(out_final[0])
            arr = out_final[1]
            try:
                import numpy as _np
                arr_np = _np.asarray(arr)
            except Exception:
                arr_np = None
            if arr_np is not None:
                if arr_np.dtype.kind == 'f':
                    arr_np = (arr_np * 32767).astype(_np.int16)
                elif arr_np.dtype != _np.int16:
                    arr_np = arr_np.astype(_np.int16)
                import wave
                fname = GENERATED_DIR / f"gen_{datetime.now().strftime('%Y%m%d%H%M%S%f')}.wav"
                with wave.open(str(fname), 'wb') as wf:
                    if arr_np.ndim == 1:
                        nch = 1
                        frames = arr_np.tobytes()
                    else:
                        nch = arr_np.shape[0]
                        frames = arr_np.T.tobytes()
                    wf.setnchannels(nch)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(frames)
                out_path = str(fname)
        elif isinstance(out_final, (bytes, bytearray)):
            fname = GENERATED_DIR / f"gen_{datetime.now().strftime('%Y%m%d%H%M%S%f')}.wav"
            with open(fname, 'wb') as wf:
                wf.write(out_final)
            out_path = str(fname)
        elif isinstance(out_final, str) and os.path.exists(out_final):
            fname = GENERATED_DIR / f"gen_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_" + Path(out_final).name
            shutil.copy(out_final, fname)
            out_path = str(fname)
    except Exception as e:
        print(f"[save_generated_audio_fast] normalization failed: {e}")
        out_path = None

    if not isinstance(saved_state, dict):
        saved_state = {'last_text': '', 'last_main': None, 'files': []}

    prev_text = saved_state.get('last_text', '')
    if normalize_compare_text(text) != normalize_compare_text(prev_text):
        try:
            for p in list(GENERATED_DIR.iterdir()):
                try:
                    if out_path and str(p) == str(out_path):
                        continue
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass
        except Exception:
            pass
        saved_state['files'] = []
        saved_state['last_text'] = text
        saved_state['last_main'] = out_path
        return out_path, None, None, None, saved_state, last_seed

    prev_main = saved_state.get('last_main')
    files = saved_state.get('files', [])
    if prev_main and os.path.exists(prev_main):
        try:
            dst_name = f"arch_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_" + Path(prev_main).name
            dst = GENERATED_DIR / dst_name
            shutil.copy(prev_main, dst)
            files.insert(0, str(dst))
            if len(files) > 3:
                old = files.pop()
                try:
                    if old and os.path.exists(old):
                        os.remove(old)
                except Exception:
                    pass
            saved_state['files'] = files
        except Exception as e:
            print(f"[save_generated_audio_fast] failed to archive prev_main: {e}")

    saved_state['last_main'] = out_path
    s1 = files[0] if len(files) > 0 else None
    s2 = files[1] if len(files) > 1 else None
    s3 = files[2] if len(files) > 2 else None
    return out_path, s1, s2, s3, saved_state, last_seed

def init_ui():
    try:
        if GENERATED_DIR.exists():
            for p in list(GENERATED_DIR.iterdir()):
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                    elif p.is_dir():
                        shutil.rmtree(p)
                except Exception as e:
                    pass
    except Exception as e:
        pass
    cfg = load_ui_config()
    limit = cfg.get("history_limit", 5)
    synth = cfg.get("synthesis_language", "中文")
    how = cfg.get("how_to_cut", "凑四句一切")
    speed_val = cfg.get("speed", 1.0)
    pause_val = cfg.get("pause_seconds", 0.3)
    topk_val = cfg.get("top_k", 15)
    topp_val = cfg.get("top_p", 1.0)
    temp_val = cfg.get("temperature", 1.0)

    history = load_history()
    labels = [format_label(e) for e in history]

    hist_value = None
    last_preset = cfg.get("last_preset", "")
    if last_preset:
        for e in history:
            if e.get('preset') == last_preset:
                hist_value = format_label(e)
                get_header(header_author)
                break

    return (
        gr.update(value=limit),
        gr.update(value=synth),
        gr.update(value=how),
        gr.update(value=speed_val),
        gr.update(value=pause_val),
        gr.update(value=topk_val),
        gr.update(value=topp_val),
        gr.update(value=temp_val),
        gr.update(choices=labels, value=hist_value),
    )

with gr.Blocks(title="GPT-SoVITS WebUI", analytics_enabled=False, js=js, css=css) as app:
    gr.HTML(
        top_html.format(
            i18n("本软件以MIT协议开源, 作者不对软件具备任何控制力, 使用软件者、传播软件导出的声音者自负全责.")
            + i18n("如不认可该条款, 则不能使用或引用软件包内任何代码和文件. 详见根目录LICENSE.")
        ),
        elem_classes="markdown",
    )

    with gr.Column():
        # with gr.Group():
        gr.Markdown(value=i18n("模型切换"))
        with gr.Row():
            GPT_dropdown = gr.Dropdown(
                label=i18n("GPT模型列表"),
                choices=sorted(GPT_names, key=custom_sort_key),
                value=gpt_path,
                interactive=True,
            )
            SoVITS_dropdown = gr.Dropdown(
                label=i18n("SoVITS模型列表"),
                choices=sorted(SoVITS_names, key=custom_sort_key),
                value=sovits_path,
                interactive=True,
            )
            refresh_button = gr.Button(i18n("刷新模型路径"), variant="primary")
            refresh_button.click(fn=change_choices, inputs=[], outputs=[SoVITS_dropdown, GPT_dropdown])

    with gr.Row():
        with gr.Column():
            gr.Markdown(value=i18n("*请上传并填写参考信息"))
            with gr.Row():
                inp_ref = gr.Audio(label=i18n("主参考音频(请上传3~10秒内参考音频，超过会报错！)"), type="filepath")
                inp_refs = gr.File(
                    label=i18n("辅参考音频(可选多个，或不选)"),
                    file_count="multiple",
                    visible=True if model_version != "v3" else False,
                )
            prompt_text = gr.Textbox(label=i18n("主参考音频的文本"), value="", lines=2)
            with gr.Row():
                prompt_language = gr.Dropdown(
                    label=i18n("主参考音频的语种"), choices=list(dict_language.keys()), value=i18n("中文")
                )
                with gr.Column():
                    ref_text_free = gr.Checkbox(
                        label=i18n("开启无参考文本模式。不填参考文本亦相当于开启。"),
                        value=False,
                        interactive=True if model_version != "v3" else False,
                        show_label=True,
                    )
                    gr.Markdown(
                        i18n("使用无参考文本模式时建议使用微调的GPT")
                        + "<br>"
                        + i18n("听不清参考音频说的啥(不晓得写啥)可以开。开启后无视填写的参考文本。")
                    )

        with gr.Column():
            gr.Markdown(value=i18n("*请填写需要合成的目标文本和语种模式"))
            text = gr.Textbox(label=i18n("需要合成的文本"), value="", lines=20, max_lines=20)
            text_language = gr.Dropdown(
                label=i18n("需要合成的文本的语种"), choices=list(dict_language.keys()), value=i18n("中文")
            )

    with gr.Group():
        presets_header = gr.Markdown(header_author)
        with gr.Row(equal_height=True):
            with gr.Column(scale=2):
                with gr.Row():
                    delete_button = gr.Button("删除预设", variant="secondary")
                    preset_name_input = gr.Textbox(label="给新预设起个名字")
                    save_button = gr.Button("保存预设", variant="primary")
                    presets_dropdown = gr.Dropdown(label="该模型下已保存的预设", choices=[], value=None)
            with gr.Column(scale=1):
                with gr.Row():
                    history_dropdown = gr.Dropdown(label="历史记录", choices=get_labels(), value=None, container=True, scale=100)
        with gr.Row(equal_height=True):
            with gr.Column(scale=2):
                status_tag = gr.Text(label="状态", scale=100)
            with gr.Column(scale=1):
                history_limit_slider = gr.Slider(minimum=5, maximum=12, value=5, step=1, label="历史记录保存数量")

    with gr.Group():
        gr.Markdown(value=i18n("推理设置"))
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    batch_size = gr.Slider(
                        minimum=1, maximum=200, step=1, label=i18n("batch_size"), value=20, interactive=True
                    )
                    sample_steps = gr.Radio(
                        label=i18n("采样步数(仅对V3/4生效)"), value=32, choices=[4, 8, 16, 32, 64, 128], visible=True
                    )
                with gr.Row():
                    fragment_interval = gr.Slider(
                        minimum=0.01, maximum=1, step=0.01, label=i18n("分段间隔(秒)"), value=0.3, interactive=True
                    )
                    speed_factor = gr.Slider(
                        minimum=0.6, maximum=1.65, step=0.05, label="语速", value=1.0, interactive=True
                    )
                with gr.Row():
                    top_k = gr.Slider(minimum=1, maximum=100, step=1, label=i18n("top_k"), value=5, interactive=True)
                    top_p = gr.Slider(minimum=0, maximum=1, step=0.05, label=i18n("top_p"), value=1, interactive=True)
                with gr.Row():
                    temperature = gr.Slider(
                        minimum=0, maximum=1, step=0.05, label=i18n("temperature"), value=1, interactive=True
                    )
                    repetition_penalty = gr.Slider(
                        minimum=0, maximum=2, step=0.05, label=i18n("重复惩罚"), value=1.35, interactive=True
                    )
                with gr.Row():
                    stop_infer = gr.Button(i18n("终止合成"), variant="secondary")
                    inference_button = gr.Button(i18n("合成语音"), variant="primary") 
                    
            with gr.Column():
                with gr.Row():
                    how_to_cut = gr.Dropdown(
                        label=i18n("怎么切"),
                        choices=[
                            i18n("不切"),
                            i18n("凑四句一切"),
                            i18n("凑50字一切"),
                            i18n("按中文句号。切"),
                            i18n("按英文句号.切"),
                            i18n("按标点符号切"),
                        ],
                        value=i18n("凑四句一切"),
                        interactive=True,
                        scale=1,
                    )
                    super_sampling = gr.Checkbox(
                        label=i18n("音频超采样(仅对V3生效))"), value=False, interactive=True, show_label=True
                    )

                with gr.Row():
                    parallel_infer = gr.Checkbox(label=i18n("并行推理"), value=True, interactive=True, show_label=True)
                    split_bucket = gr.Checkbox(
                        label=i18n("数据分桶(并行推理时会降低一点计算量)"),
                        value=True,
                        interactive=True,
                        show_label=True,
                    )

                with gr.Row():
                    seed = gr.Number(label=i18n("随机种子"), value=-1)
                    keep_random = gr.Checkbox(label=i18n("保持随机"), value=True, interactive=True, show_label=True)

                output = gr.Audio(label=i18n("输出的语音"))
                
        with gr.Accordion(label=i18n("前三次的合成结果"), open=False):
            with gr.Row():
                saved_a1 = gr.Audio(label=i18n("上一次合成的结果"), scale=1)
                saved_a2 = gr.Audio(label=i18n("上上次合成的结果"), scale=1)
                saved_a3 = gr.Audio(label=i18n("上上上次合成的结果 (即将被丢弃)"), scale=1)
        saved_audio_state = gr.State(value={'last_text': '', 'last_main': None, 'files': []})
        
    pending_preset = gr.State(value="")
    save_button.click(
        fn=save_preset,
        inputs=[preset_name_input, GPT_dropdown, SoVITS_dropdown, inp_ref, prompt_text, prompt_language, inp_refs],
        outputs=[presets_dropdown, status_tag, history_dropdown]
    )      
    presets_dropdown.change(
        fn=apply_preset,
        inputs=[GPT_dropdown, SoVITS_dropdown, presets_dropdown, history_limit_slider],
        outputs=[pending_preset, inp_ref, prompt_text, prompt_language, inp_refs, status_tag, history_dropdown]
    )
    delete_button.click(
        fn=delete_preset,
        inputs=[presets_dropdown, GPT_dropdown, SoVITS_dropdown],
        outputs=[presets_dropdown, status_tag, history_dropdown]
    )
    history_dropdown.change(
        fn=history_selected,
        inputs=[history_dropdown],
        outputs=[pending_preset, GPT_dropdown, SoVITS_dropdown, presets_dropdown, prompt_language, history_dropdown]
    )

    # 当任一模型下拉发生变化时，尝试自动匹配另一侧同名模型，刷新预设并清空输入
    GPT_dropdown.change(fn=on_gpt_change, inputs=[GPT_dropdown, SoVITS_dropdown, presets_dropdown, pending_preset], outputs=[presets_dropdown, inp_ref, prompt_text, prompt_language, inp_refs, status_tag, SoVITS_dropdown, pending_preset])
    SoVITS_dropdown.change(fn=on_sovits_change, inputs=[SoVITS_dropdown, GPT_dropdown, presets_dropdown, pending_preset], outputs=[presets_dropdown, inp_ref, prompt_text, prompt_language, inp_refs, status_tag, GPT_dropdown, pending_preset])

    inference_button.click(
        fn=save_generated_audio_fast,
        inputs=[
            text,
            text_language,
            inp_ref,
            inp_refs,
            prompt_text,
            prompt_language,
            top_k,
            top_p,
            temperature,
            how_to_cut,
            batch_size,
            speed_factor,
            ref_text_free,
            split_bucket,
            fragment_interval,
            seed,
            keep_random,
            parallel_infer,
            repetition_penalty,
            sample_steps,
            super_sampling,
            saved_audio_state,
        ],
        outputs=[output, saved_a1, saved_a2, saved_a3, saved_audio_state, seed],
    ).then(
        fn=save_ui_config,
        inputs=[history_limit_slider, presets_dropdown, text_language, how_to_cut, speed_factor, fragment_interval, top_k, top_p, temperature],
        outputs=[status_tag]
    )
    stop_infer.click(tts_pipeline.stop, [], [])
    SoVITS_dropdown.change(
        change_sovits_weights,
        [SoVITS_dropdown, prompt_language, text_language],
        [
            prompt_language,
            text_language,
            prompt_text,
            prompt_language,
            text,
            text_language,
            sample_steps,
            inp_refs,
            ref_text_free,
            inference_button,
        ],
    )  #
    GPT_dropdown.change(tts_pipeline.init_t2s_weights, [GPT_dropdown], [])

    app.load(fn=init_ui, outputs=[
            history_limit_slider,
            text_language,
            how_to_cut,
            speed_factor,
            fragment_interval,
            top_k,
            top_p,
            temperature,
            history_dropdown,
        ])
    
    with gr.Group():
        gr.Markdown(
            value=i18n(
                "文本切分工具。太长的文本合成出来效果不一定好，所以太长建议先切。合成会根据文本的换行分开合成再拼起来。"
            )
        )
        with gr.Row():
            text_inp = gr.Textbox(label=i18n("需要合成的切分前文本"), value="", lines=4)
            with gr.Column():
                _how_to_cut = gr.Radio(
                    label=i18n("怎么切"),
                    choices=[
                        i18n("不切"),
                        i18n("凑四句一切"),
                        i18n("凑50字一切"),
                        i18n("按中文句号。切"),
                        i18n("按英文句号.切"),
                        i18n("按标点符号切"),
                    ],
                    value=i18n("凑四句一切"),
                    interactive=True,
                )
                cut_text = gr.Button(i18n("切分"), variant="primary")

            def to_cut(text_inp, how_to_cut):
                if len(text_inp.strip()) == 0 or text_inp == []:
                    return ""
                method = get_method(cut_method[how_to_cut])
                return method(text_inp)

            text_opt = gr.Textbox(label=i18n("切分后文本"), value="", lines=4)
            cut_text.click(to_cut, [text_inp, _how_to_cut], [text_opt])
        gr.Markdown(value=i18n("后续将支持转音素、手工修改音素、语音合成分步执行。"))

if __name__ == "__main__":
    app.queue().launch(  # concurrency_count=511, max_size=1022
        server_name="0.0.0.0",
        inbrowser=True,
        share=is_share,
        server_port=infer_ttswebui,
        # quiet=True,
    )
