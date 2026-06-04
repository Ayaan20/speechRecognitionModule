from funasr import AutoModel

model = AutoModel(
    model="iic/SenseVoiceSmall",
    trust_remote_code=True,
    remote_code="./model.py",
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cpu",
    disable_update=True,   # stops the version check warning
)

audio_file="/Users/mohdayaan/Documents/Projects/SenseVoice/output10.wav",   # <-- put your audio file path here
# audio_file="/Users/mohdayaan/Documents/Projects/SenseVoice/happy.m4a",   # <-- put your audio file path here

res = model.generate(
    input=audio_file,
    cache={},
    language="auto",
    use_itn=True,
    batch_size_s=60,
    merge_vad=True,
    merge_length_s=15,
    ban_emo_unk=True,   # KEY FIX: no more EMO_UNKNOWN
)

raw = res[0]["text"]
print("RAW:", raw)

# Parse and display cleanly
import re
language = re.search(r'<\|(\w+)\|>', raw)
emotion  = re.search(r'<\|(HAPPY|SAD|ANGRY|FEARFUL|DISGUSTED|SURPRISED|NEUTRAL)\|>', raw)
event    = re.search(r'<\|(Speech|BGM|Applause|Laughter|Cry|Cough|Sneeze|Breath|Noise|Silence)\|>', raw)
text     = re.sub(r'<\|[^|]+\|>', '', raw).strip()

emoji_map = {
    "HAPPY": "😊", "SAD": "😔", "ANGRY": "😡",
    "FEARFUL": "😨", "DISGUSTED": "🤢", "SURPRISED": "😲", "NEUTRAL": "😐"
}
event_map = {
    "Speech": "🗣️", "BGM": "🎵", "Applause": "👏",
    "Laughter": "😄", "Cry": "😢", "Cough": "😷",
    "Sneeze": "🤧", "Breath": "💨", "Noise": "🔊", "Silence": "🤫"
}

emo = emotion.group(1) if emotion else "UNKNOWN"
evt = event.group(1) if event else "Speech"
lang = language.group(1) if language else "?"

print(f"\n📝 Text:     {text}")
print(f"🌍 Language: {lang.upper()}")
print(f"💬 Emotion:  {emoji_map.get(emo, '❓')} {emo}")
print(f"🔊 Event:    {event_map.get(evt, '❓')} {evt}")