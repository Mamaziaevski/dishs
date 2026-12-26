from fastapi import HTTPException, File, UploadFile, FastAPI
import uvicorn
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import io


class Food(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 16 * 16, 128),
        nn.ReLU(),
        nn.Linear(128, 3)
    )

  def forward(self, dishs):
    dishs = self.first(dishs)
    dishs = self.second(dishs)
    return dishs

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip()
])

app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Food().to(device)
model.load_state_dict(torch.load("dish.pth", map_location=device))
model = model.eval()

mapping = {
    0: "pizza",
    1: "steak",
    2: "sushi"
}

@app.post("/predict001")
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Файл пустой")

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img_tensor = train_transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            pred = outputs.argmax(dim=1).item()

        return {"result": mapping[pred]}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8009)