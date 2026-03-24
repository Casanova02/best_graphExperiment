# train_fpr.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

def main():
    data_dir = '/lung/organized_data/fpr_dataset'
    batch_size = 32
    num_epochs = 100 
    learning_rate = 1e-4
    patience = 7 # Early Stopping
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=(x == 'train'), num_workers=4)
        for x in ['train', 'val']
    }

    print(f"Clases detectadas: {image_datasets['train'].classes}")
    print(f"Muestras de entrenamiento: {len(image_datasets['train'])}")
    print(f"Muestras de validación: {len(image_datasets['val'])}")

    # Modelo DenseNet-121
    model = models.densenet121(models.DenseNet121_Weights.DEFAULT)   #(Weights = models.DenseNet121_Weights.DEFAULT)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    # YA NO USAMOS PESOS porque el dataset fue balanceado con data augmentation
    criterion = nn.CrossEntropyLoss() 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_loss = float('inf')
    best_auc = 0.0
    trigger_times = 0
    best_model_path = "./densenet121_fpr_best.pth"

    for epoch in range(num_epochs):
        print(f'\nÉpoca {epoch+1}/{num_epochs}')
        print('-' * 20)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            
            # Listas para almacenar predicciones y calcular métricas con sklearn
            all_labels = []
            all_preds = []
            all_probs = []

            for inputs, labels in tqdm(dataloaders[phase], desc=f"Iterando {phase}"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    
                    # Extraer probabilidades y predicciones discretas
                    probs = torch.softmax(outputs, dim=1)[:, 1] # Probabilidad de ser clase 1 (TP)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                
                # Guardar en memoria de CPU para sklearn
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.detach().cpu().numpy())

            # --- CÁLCULO DE MÉTRICAS ---
            epoch_loss = running_loss / len(image_datasets[phase])
            
            # Matriz de confusión para sacar TN, FP, FN, TP
            tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
            
            epoch_acc = (tp + tn) / (tp + tn + fp + fn)
            epoch_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0      # Sensibilidad (Acierto en TP)
            epoch_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0        # Especificidad (Acierto en FP)
            epoch_prec = precision_score(all_labels, all_preds, zero_division=0)
            
            try:
                epoch_auc = roc_auc_score(all_labels, all_probs)
            except ValueError:
                epoch_auc = 0.5 # Por si en un batch muy raro solo hay 1 clase

            print(f'{phase.upper()} -> Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | AUC: {epoch_auc:.4f}')
            print(f'         -> Recall (Acierto TP): {epoch_recall:.4f} | Specificity (Acierto FP): {epoch_spec:.4f}')
            print(f'         -> Precision: {epoch_prec:.4f}')

            # Early Stopping basado en Loss de Validación
            if phase == 'val':
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_auc = epoch_auc
                    torch.save(model.state_dict(), best_model_path)
                    trigger_times = 0
                    print(f"🌟 ¡Mejor modelo guardado! (Loss bajó a {best_loss:.4f})")
                else:
                    trigger_times += 1
                    print(f"⚠️ Sin mejora. Early Stopping: {trigger_times}/{patience}")

        if trigger_times >= patience:
            print(f"\n🛑 Early Stopping en época {epoch+1}.")
            break

    print(f'\n✅ Entrenamiento completado. Mejor Loss Val: {best_loss:.4f} | Mejor AUC Val: {best_auc:.4f}')

if __name__ == '__main__':
    main()