import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

checkpoint_path = "CourseworkModel.pt"
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

class StrongCNN(nn.Module):
    def __init__(self,num_classes=9):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32,  kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64,  kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128,  kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256,  kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 512,  kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

@st.cache_resource
def load_model():
    model = StrongCNN()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    model.eval()

    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),    
])

age_labels = [
    "0-2", "3-9", "10-19", "20-29",
    "30-39", "40-49", "50-59",
    "60-69", "70+"
]


st.title("👤 Age Prediction App")
st.write("Upload a face image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    input_tensor = transform(image).unsqueeze(0)

    # Predict
    with torch.no_grad():
        logits = model(input_tensor)
        outputs = model(input_tensor)
        pred = torch.argmax(outputs, dim=1).item()
        probabilities = torch.nn.functional.softmax(logits, dim=1)[0]
        confidence, winning_index = torch.max(probabilities, dim=0)
        

    st.success(f"Predicted Age Group: {age_labels[pred]}")
    st.success(f"Confidence: {confidence.item() * 100:.2f}%")")
