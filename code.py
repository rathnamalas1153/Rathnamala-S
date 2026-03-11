import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from torchvision.utils import save_image

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)



DATASET_PATH = r"Enter Your Dataset Path"
DATASET_NAME = os.path.basename(DATASET_PATH)
PROCESSED_PATH = r"Preprocesed Image Path"
EPOCHS = 5
BATCH_SIZE = 16
LR = 0.001
SEED = 42



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])



dataset = datasets.ImageFolder(DATASET_PATH, transform)
classes = dataset.classes



print("\nSaving Processed Images...")

for cls in classes:
    os.makedirs(os.path.join(PROCESSED_PATH, cls), exist_ok=True)

loader = DataLoader(dataset, batch_size=1, shuffle=False)

for i, (img, label) in enumerate(loader):

    class_name = classes[label.item()]
    save_dir = os.path.join(PROCESSED_PATH, class_name)

    save_path = os.path.join(save_dir, f"img_{i}.png")

    save_image(img, save_path)

print("Processed Images Saved!\n")



indices = list(range(len(dataset)))
random.shuffle(indices)

n_train = int(0.8 * len(dataset))
n_val = int(0.1 * len(dataset))

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]

train_set = Subset(dataset, train_idx)
val_set = Subset(dataset, val_idx)
test_set = Subset(dataset, test_idx)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)



class PDNNHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()

        self.fc1 = nn.Linear(in_features,512)
        self.act1 = nn.Sigmoid()

        self.fc2 = nn.Linear(512,256)
        self.act2 = nn.Sigmoid()

        self.out = nn.Linear(256,num_classes)

    def forward(self,x):

        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.out(x)


class WCE_PDNN(nn.Module):

    def __init__(self,num_classes):

        super().__init__()

        backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )

        in_features = backbone.classifier[1].in_features

        backbone.classifier = nn.Identity()

        for p in backbone.parameters():
            p.requires_grad = False

        self.backbone = backbone
        self.pdnn = PDNNHead(in_features,num_classes)

    def forward(self,x):

        feats = self.backbone(x)
        return self.pdnn(feats)


model = WCE_PDNN(len(classes)).to(device)

optimizer = torch.optim.Adam(model.parameters(),lr=LR)
loss_fn = nn.CrossEntropyLoss()


def train_epoch(loader):

    model.train()

    total_loss = 0
    y_true=[]
    y_pred=[]

    for x,y in loader:

        x,y = x.to(device),y.to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = loss_fn(logits,y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()*x.size(0)

        preds = torch.argmax(logits,1)

        y_true.append(y.cpu().numpy())
        y_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    acc = accuracy_score(y_true,y_pred)

    return total_loss/len(loader.dataset),acc



@torch.no_grad()
def evaluate(loader):

    model.eval()

    total_loss = 0
    y_true=[]
    y_pred=[]
    y_prob=[]

    for x,y in loader:

        x,y = x.to(device),y.to(device)

        logits = model(x)

        probs = torch.softmax(logits,1)

        loss = loss_fn(logits,y)

        total_loss += loss.item()*x.size(0)

        preds = torch.argmax(probs,1)

        y_true.append(y.cpu().numpy())
        y_pred.append(preds.cpu().numpy())
        y_prob.append(probs.cpu().numpy())

    return (
        total_loss/len(loader.dataset),
        np.concatenate(y_true),
        np.concatenate(y_pred),
        np.concatenate(y_prob)
    )


best_acc = 0

for epoch in range(EPOCHS):

    train_loss,train_acc = train_epoch(train_loader)

    val_loss,y_t,y_p,y_prob = evaluate(val_loader)

    val_acc = accuracy_score(y_t,y_p)

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("Train Accuracy:",train_acc)
    print("Validation Accuracy:",val_acc)

    if val_acc > best_acc:

        best_acc = val_acc
        torch.save(model.state_dict(),"best_pdnn_model.pt")


print("\nTesting Best Model...\n")

model.load_state_dict(torch.load("best_pdnn_model.pt"))

test_loss,y_true,y_pred,y_prob = evaluate(test_loader)


acc = accuracy_score(y_true,y_pred)

precision_macro,recall_macro,f1_macro,_ = precision_recall_fscore_support(
    y_true,y_pred,average="macro"
)

precision_w,recall_w,f1_w,_ = precision_recall_fscore_support(
    y_true,y_pred,average="weighted"
)

cm = confusion_matrix(y_true,y_pred)

kappa = cohen_kappa_score(y_true,y_pred)
mcc = matthews_corrcoef(y_true,y_pred)

specificity_list=[]
npv_list=[]

for i in range(len(classes)):

    TP = cm[i,i]
    FN = cm[i,:].sum() - TP
    FP = cm[:,i].sum() - TP
    TN = cm.sum()-(TP+FP+FN)

    specificity = TN/(TN+FP) if (TN+FP)>0 else 0
    npv = TN/(TN+FN) if (TN+FN)>0 else 0

    specificity_list.append(specificity)
    npv_list.append(npv)

try:

    roc = roc_auc_score(
        np.eye(len(classes))[y_true],
        y_prob,
        multi_class="ovr",
        average="macro"
    )

except:

    roc="N/A"

try:

    pr = average_precision_score(
        np.eye(len(classes))[y_true],
        y_prob,
        average="macro"
    )

except:

    pr="N/A"


print("\n========== FINAL TEST RESULTS ==========\n")
print("Dataset Name :", DATASET_NAME)
print("Accuracy:",acc)

print("\n--- Macro Average ---")

print("Precision:",precision_macro)
print("Recall:",recall_macro)
print("F1:",f1_macro)

print("\n--- Weighted Average ---")

print("Precision:",precision_w)
print("Recall:",recall_w)
print("F1:",f1_w)

print("\n--- Per-Class Specificity & NPV ---")

for i,cls in enumerate(classes):

    print(f"{cls} -> Specificity:{specificity_list[i]:.4f}  NPV:{npv_list[i]:.4f}")

print("\nKappa:",kappa)
print("MCC:",mcc)
print("ROC-AUC:",roc)
print("PR-AUC:",pr)

print("\nConfusion Matrix:\n",cm)

print("\nClassification Report:\n")

print(classification_report(y_true,y_pred,target_names=classes))