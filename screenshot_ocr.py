from pathlib import Path

from rapidocr import RapidOCR


def read_screenshot(image_path:str)->str:
    engine = RapidOCR()
    result = engine(image_path)
    text = result.txts or ()
    return "\n".join(text)

if __name__ == "__main__":
    path = Path(__file__).resolve().parent /"upload_error_demo.png"
    print(read_screenshot(str(path)))