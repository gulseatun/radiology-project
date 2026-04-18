"""
inference_model.py — MODEL layer.
Loads the MedGemma + LoRA model once at startup.
Provides a generate() method that takes slice images and returns a report.
"""
import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import PeftModel

from app.config import (
    MODEL_ID,
    LORA_DIR,
    HF_TOKEN,
    MAX_NEW_TOKENS,
    REPETITION_PENALTY,
    NO_REPEAT_NGRAM_SIZE,
)


PROMPT_TR = """Sen, 3D BT (Bilgisayarlı Tomografi) görüntülerini yorumlayan uzman bir radyoloji asistanısın.
Görevin, yalnızca görüntüde desteklenen bulgulara dayanarak TÜRKÇE, yapılandırılmış ve profesyonel bir radyoloji raporu üretmektir.

Aşağıdaki kurallara kesin olarak uy:
1. Rapor tamamen TÜRKÇE olmalıdır.
2. Rapor yalnızca şu iki başlığı içermelidir:
   Bulgular:
   İzlenim:
3. "Klinik Bilgi", "Teknik", "Öneri", "Karşılaştırma", "Not" gibi ek başlıklar ekleme.
4. Görüntüde açıkça desteklenmeyen hiçbir bilgi uydurma.
5. Kesin tanı dili yerine radyolojik değerlendirme dili kullan.
6. Emin olunmayan durumlarda "şüpheli", "belirsiz", "ayırt edilemedi", "net değerlendirilemedi" gibi temkinli ifadeler kullan.
7. Bulgular kısmında görüntüde izlenen yapıları sistematik ve akıcı biçimde açıkla; önemli negatif bulgular yalnızca anlamlıysa belirt.
8. İzlenim kısmında en önemli bulguları kısa, net ve klinik açıdan özetleyici şekilde yaz.
9. Gereksiz tekrar yapma; Bulgular ile İzlenim birbiriyle uyumlu olsun.
10. Çıktı düz yazı biçiminde olsun; JSON, madde işareti, açıklama veya ek yorum üretme.

Rapor formatı tam olarak şöyle olmalıdır:

Bulgular:
[Görüntüde saptanan radyolojik bulguları açık, düzenli ve profesyonel bir dille yaz.]

İzlenim:
[Bulguların kısa ve öz radyolojik özetini yaz. En önemli sonuçları önceliklendir. Kesin olmayan durumlarda temkinli ifade kullan.]

Ek yazım kuralları:
- Anatomik bölgeleri uygun tıbbi terminoloji ile belirt.
- Boyut, yerleşim, yoğunluk, yaygınlık ve eşlik eden bulgular varsa ifade et.
- Normal bulguları ancak rapor bütünlüğü açısından gerekli olduğunda yaz.
- Çelişkili ifade kullanma.
- Çıktı yalnızca rapor metni olsun.
"""


class InferenceModel:
    """
    Singleton-style model service.
    Call load() once at startup, then generate() for each request.
    """

    def __init__(self):
        self.model = None
        self.processor = None
        self._loaded = False

    def load(self):
        """Load base model + LoRA adapter into GPU. Called once at startup."""
        print("[MODEL] Loading MedGemma + LoRA...")

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        base = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            token=HF_TOKEN,
            device_map="auto",
            quantization_config=bnb,
        )

        self.model = PeftModel.from_pretrained(base, str(LORA_DIR))
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
        self._loaded = True

        print(f"[MODEL] Loaded. LoRA: {LORA_DIR}")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def generate(self, slice_images: list[Image.Image]) -> str:
        """
        Generate a Turkish radiology report from CT slice images.

        Args:
            slice_images: List of PIL RGB images (preprocessed CT slices).

        Returns:
            Generated Turkish radiology report text.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Build message with prompt + interleaved images
        content = [{"type": "text", "text": PROMPT_TR}]
        for i, im in enumerate(slice_images, 1):
            content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": f"SLICE {i}"})

        messages = [{"role": "user", "content": content}]

        # Tokenize
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            continue_final_message=False,
            return_tensors="pt",
            tokenize=True,
            return_dict=True,
        )

        # Generate
        with torch.inference_mode():
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                use_cache=True,
            )

        # Post-process: strip input text from output
        out_text = self.processor.post_process_image_text_to_text(
            generated, skip_special_tokens=True
        )[0]

        in_text = self.processor.post_process_image_text_to_text(
            inputs["input_ids"], skip_special_tokens=True
        )[0]

        pos = out_text.find(in_text)
        if 0 <= pos <= 2:
            out_text = out_text[pos + len(in_text) :].strip()

        return out_text


# ── Singleton instance ─────────────────────────────────
inference_model = InferenceModel()
