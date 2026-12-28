# MemeGPT

Монгол хэлээр өгсөн хүсэлтээс meme-ийн загвар сонгож, зураг дээрх бичвэрийг зохиох зорилготой жижиг decoder-only Transformer. PyTorch дээр архитектур, сургалт, үнэлгээ, inference-ийг хэрэгжүүлсэн. Pillow нь тэмдэглэсэн зургийн талбаруудад текст байрлуулна.

**Судалгааны хувилбар.** Энд source code, тохиргоо болон тестүүд бий. Сургалтын өгөгдөл, tokenizer-ийн сургасан файл, model weights, зураг, фонт тусдаа хадгалагдана. ImgFlip эх өгөгдлийн дахин түгээх эрх тодорхойгүй.

## Эхний туршилт

Python 3.12 орчинд repo-ийн үндсэн хавтаснаас ажиллуулна. Дараах жишээнд dataset эсвэл checkpoint хэрэггүй.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

PYTHONPATH=src python - <<'PY'
import torch
from gpt_v3 import GPT, GPTConfig

model = GPT(GPTConfig()).eval()
with torch.inference_mode():
    logits, _ = model(torch.tensor([[1, 2, 3]]))
print(model.count_parameters(), tuple(logits.shape))
PY
```

Хүлээгдэх үр дүн нь `1874688 (1, 3, 8192)`. Санамсаргүй жинтэй Small загвар нэг дараалал дахь гурван байрлал бүрд 8,192 token-ий оноо гаргана.

## Pipeline-ийн тест

Хэл таних тестүүдэд fastText-ийн `lid.176.ftz` хэрэгтэй.

```bash
python -m pip install -r requirements-corpus.txt
mkdir -p data/pretraining/tools
curl -fL https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz -o data/pretraining/tools/lid.176.ftz
python -m unittest tests/test_pretraining_pipeline.py -v
```

Бусад сургалт, inference болон интеграцийн тестүүдэд тусдаа локал өгөгдөл, tokenizer, checkpoint шаардлагатай.

## Кодын бүтэц

| Ажил | Эхлэх файл |
|---|---|
| Bigram болон эхний Transformer | [model.py](src/model.py), [gpt.py](src/gpt.py) |
| Монгол текст цэвэрлэх, хуваах | [Corpus pipeline](pipeline/pretraining/README.md) |
| Meme хөрвүүлэлт, шалгалт | [Localization](pipeline/LOCALIZATION.md) |
| SentencePiece BPE | [train_tokenizer.py](pipeline/pretraining/train_tokenizer.py) |
| v3 архитектур, pretraining | [gpt_v3.py](src/gpt_v3.py), [train_pretrain.py](src/train_pretrain.py) |
| Instruction fine-tuning | [train_sft.py](src/train_sft.py) |
| Үнэлгээ, текст үүсгэх | [evaluate_meme_v3.py](src/evaluate_meme_v3.py), [generate_meme_v3.py](src/generate_meme_v3.py) |
| Зурагт бичвэр байрлуулах | [renderer.py](src/renderer.py) |

## Туршилтын үр дүн

Доорх хэмжилтүүдийг Apple MPS дээр хийсэн. Хүснэгтийн мөр бүрийг ижил даалгавартай мөртэй харьцуулна.

| Даалгавар | Загвар | Параметр | Validation loss |
|---|---|---:|---:|
| Монгол текст | Base Small | 1,874,688 | 4.6752 |
| Монгол текст | Base Medium | 4,291,584 | 4.3316 |
| Meme | Small, scratch | 1,874,688 | 2.9164 |
| Meme | Small, pretrained + SFT | 1,874,688 | 2.4735 |

833 validation хүсэлтээс pretrained Small загварын 809 хариу бүтцийн шалгалт давсан. Хошигнолын чанар, Монгол хэлний утга холбоог хүнээр үнэлэх ажил үлдсэн. Хуулбар илрүүлэх одоогийн код Англи эхийг харьцуулдаг тул Монгол бичвэрийн давхцалд `captions_mn` талбарыг ашиглан дахин шалгах шаардлагатай.

## Өгөгдлийн эх сурвалж

Meme жишээнүүдийг [ImgFlip575K](https://github.com/schesa/ImgFlip575K_Dataset) сангаас сонгож Монгол хэл рүү хөрвүүлсэн. Ерөнхий текстийн эх сурвалж, хувилбар болон лицензийн мэдээллийг [corpus config](pipeline/pretraining/config.json) дотор бүртгэсэн.
