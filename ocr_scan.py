import easyocr
import os

def main():
    print("Enter image file path:")
    path = input("> ").strip()
    if not os.path.exists(path):
        print("File not found:", path)
        return
    reader = easyocr.Reader(['en'], gpu=False)
    result = reader.readtext(path, detail=0)
    print("Detected Text:")
    print(" ".join(result))

if __name__ == "__main__":
    main()
