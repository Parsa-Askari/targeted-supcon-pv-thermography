import os
import numpy as np
from IPython.display import FileLink, display
import random
from collections import defaultdict
from typing import List, Iterator
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset,DataLoader,Sampler,BatchSampler,Subset
import math
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from torchvision import models , datasets
import matplotlib.pyplot as plt
from imblearn.over_sampling import RandomOverSampler
from torch.utils.data.sampler import WeightedRandomSampler
from collections import Counter
import seaborn as sns
from tqdm.notebook import tqdm
from PIL import Image
import copy
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.io as pio
from plotly.offline import iplot
from pathlib import Path
import plotly.express as px
from typing import List, Optional, Dict, Any, Tuple
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import iplot
import zipfile
import subprocess
import pickle
def download_file(path, download_file_name):
    os.chdir('/kaggle/working/')
    zip_name = f"/kaggle/working/{download_file_name}.zip"
    command = f"zip {zip_name} {path} -r"
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print("Unable to run zip command!")
        print(result.stderr)
        return
    display(FileLink(f'{download_file_name}.zip'))

def make_long_tail(imgs,df,to_keep):
    rng = np.random.default_rng(42)
    C=len(to_keep)
    max_class=df["label"].value_counts().max()
    print(max_class)
    img_indices = []
    for i,cl in enumerate(to_keep):
        size=int(max_class*(10**(-i/(C-1))))
        print(size)
        cl_index=np.where(df["label"].values == cl)[0]
        chose_indexes=rng.choice(cl_index,size=size,replace=False)
        img_indices += [chose_indexes]
    img_indices=np.concatenate(img_indices)
    print(img_indices)
    return imgs[img_indices] , df.loc[img_indices]

def create_df(metadata,img_path,combine_similar=False):
    if(combine_similar):
        class_mappings={"Vegetation":0,"Soiling":1,"Cracking":2}
        class_keys=["Vegetation","Soiling","Cracking"]
    dic={"image_path":[],"class":[]}
    for key in metadata:
        if metadata[key]["anomaly_class"] not in class_keys:
            continue
        dic["image_path"]+=[os.path.join(img_path,metadata[key]["image_filepath"])]
        num_class=class_mappings[metadata[key]["anomaly_class"]]
        dic["class"]+=[num_class]
    df=pd.DataFrame(dic)
    return df , class_mappings , class_keys , len(class_keys)


def draw(axes,items,index,titles,with_path=True,steps=1,cmap="jet",vmin=None,vmax=None):
    c=len(titles)
    i=0
    for item in items:
        if(with_path):
            img = Image.open(p)
        else:
            img=item
        im=axes[index].imshow(img,cmap=cmap,vmin=vmin, vmax=vmax)
        axes[index].set_title(titles[i%c])
        plt.colorbar(im, ax=axes[index], fraction=0.046, pad=0.01)
        index+=steps
        i+=1
    return index
def show_samples(sampled):
    classes=sampled["class"].unique()
    fig,axes=plt.subplots(12,5,figsize=(25,96))
    axes=axes.reshape(-1)
    i=0
    for c in classes:
        paths=sampled[sampled["class"]==c]["image_path"].values
        titles=[class_keys[c]]
        i=draw(axes,paths,i,titles)
        
def visualize_latent_dim(model,dl,targets,
                         target_classes,
                         class_keys,
                         show_aug=False,
                         name=None,
                         moco = True,
                        ):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pca_model=PCA(n_components=5)
    pca_model_2d=PCA(n_components=2)
    pca_model_3d=PCA(n_components=3)
    # reducer = UMAP(n_neighbors=15, min_dist=0.1,n_components=2,random_state=42)
    model.eval()
    c_maps=np.array(class_keys).reshape(-1)
    with torch.no_grad():
        Y=[]
        X=[]
        for n_imgs,a_imgs,y in dl:
            n_imgs=n_imgs.to(device)
            a_imgs=a_imgs.to(device)
            if(moco):
                if(show_aug):
                    _,embs=model(n_imgs,a_imgs)
                else:
                    embs,_=model(n_imgs,a_imgs)
            else :
                imgs=torch.cat([n_imgs,a_imgs],dim=0)
                b_size=imgs.shape[0]//2
                embs=model(imgs)[:b_size]
            labels=y.reshape(-1)
            str_labels=c_maps[labels].tolist()
            X+=[F.normalize(embs.to("cpu"))]
            Y+=str_labels
    str_target_labels = c_maps[target_classes]
    X=torch.cat(X,dim=0).numpy()
    # Y=torch.cat(Y,dim=0).numpy()
    t=targets.cpu().numpy()
    
    X_pca_2d=pca_model_2d.fit_transform(X)
    X_pca_3d=pca_model_3d.fit_transform(X)
    t_pca=pca_model_3d.transform(t)

    df1 = pd.DataFrame({
        "x": X_pca_3d[:,0],
        "y": X_pca_3d[:,1],
        "z": X_pca_3d[:,2],
        "class": Y,
        "dataset": "Dataset 1"
    })
    df2 = pd.DataFrame({
        "x": t_pca[:,0],
        "y": t_pca[:,1],
        "z": t_pca[:,2],
        "class": str_target_labels,
        "dataset": "Dataset 2"
    })
    df_all = pd.concat([df1, df2], ignore_index=True)
    fig1 = px.scatter_3d(
        df_all, x="x", y="y", z="z",
        color="class",  # color by class
        symbol="dataset",  # shape by dataset
        symbol_map={"Dataset 1": "circle", "Dataset 2": "cross"},
        color_discrete_sequence=px.colors.qualitative.Dark24,
        opacity=0.8,
        labels={
            "class": "Class Label",
            "dataset": "Source Dataset"
        }
    )
    fig1.for_each_trace(
        lambda trace: trace.update(marker=dict(size=20)) 
        if trace.name.endswith("Dataset 2") else trace.update(marker=dict(size=3))
    )
    fig1.write_html(name)
    model.train()
    return iplot(fig1)
    
def visualize_latent_dim2(model,dl,targets,
                         target_classes,
                         class_keys,
                         show_aug=False,
                         name=None,
                         moco = True,
                        ):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pca_model=PCA(n_components=5)
    pca_model_2d=PCA(n_components=2)
    pca_model_3d=PCA(n_components=3)
    # reducer = UMAP(n_neighbors=15, min_dist=0.1,n_components=2,random_state=42)
    model.eval()
    c_maps=np.array(class_keys).reshape(-1)
    with torch.no_grad():
        Y=[]
        X1=[]
        X2=[]
        for n_imgs,a_imgs,y in dl:
            n_imgs=n_imgs.to(device)
            a_imgs=a_imgs.to(device)
      
            imgs=torch.cat([n_imgs,a_imgs],dim=0)
            b_size=imgs.shape[0]//2
            embs=model(imgs)
            embs1 = embs[:b_size]
            embs2 = embs[b_size:]
            
            labels=y.reshape(-1)
            str_labels=c_maps[labels].tolist()
            X1+=[F.normalize(embs1.to("cpu"))]
            X2+=[F.normalize(embs2.to("cpu"))]
            Y+=str_labels
    str_target_labels = c_maps[target_classes]
    X1=torch.cat(X1,dim=0).numpy()
    X2=torch.cat(X2,dim=0).numpy()
    # Y=torch.cat(Y,dim=0).numpy()
    t=targets.cpu().numpy()
    
    X1_pca_3d=pca_model_3d.fit_transform(X1)
    X2_pca_3d=pca_model_3d.fit_transform(X2)
    t_pca=pca_model_3d.transform(t)

    df1 = pd.DataFrame({
        "x": X1_pca_3d[:,0],
        "y": X1_pca_3d[:,1],
        "z": X1_pca_3d[:,2],
        "class": Y,
        "dataset": "View1"
    })
    df2 = pd.DataFrame({
        "x": X2_pca_3d[:,0],
        "y": X2_pca_3d[:,1],
        "z": X2_pca_3d[:,2],
        "class": Y,
        "dataset": "View2"
    })
    df3 = pd.DataFrame({
        "x": t_pca[:,0],
        "y": t_pca[:,1],
        "z": t_pca[:,2],
        "class": str_target_labels,
        "dataset": "Targets"
    })
    df_all = pd.concat([df1,df2,df3], ignore_index=True)
    fig1 = px.scatter_3d(
        df_all, x="x", y="y", z="z",
        color="class",  # color by class
        symbol="dataset",  # shape by dataset
        symbol_map={"View1": "circle","View2": "diamond", "Targets": "cross"},
        color_discrete_sequence=px.colors.qualitative.Dark24,
        opacity=0.8,
        labels={
            "class": "Class Label",
            "dataset": "Source Dataset"
        }
    )
    fig1.for_each_trace(
        lambda trace: trace.update(marker=dict(size=20)) 
        if trace.name.endswith("Targets") else trace.update(marker=dict(size=4))
    )
    fig1.write_html(name)
    model.train()
    return iplot(fig1)
    
def visualize_latent_dim3(model,dl,targets,
                         target_classes,
                         class_keys,
                         show_aug=False,
                         name=None,
                         moco = True,
                        ):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pca_model=PCA(n_components=5)
    pca_model_2d=PCA(n_components=2)
    pca_model_3d=PCA(n_components=3)
    # reducer = UMAP(n_neighbors=15, min_dist=0.1,n_components=2,random_state=42)
    model.eval()
    c_maps=np.array(class_keys).reshape(-1)
    with torch.no_grad():
        Y=[]
        X=[]
        for imgs,y in dl:
            imgs=imgs.to(device)
            embs=model(imgs)
            
            labels=y.reshape(-1)
            str_labels=c_maps[labels].tolist()
            
            X+=[F.normalize(embs.to("cpu"))]
            Y+=str_labels
            
    str_target_labels = c_maps[target_classes]
    X=torch.cat(X,dim=0).numpy()
    # Y=torch.cat(Y,dim=0).numpy()
    t=targets.cpu().numpy()
    
    X_pca_3d=pca_model_3d.fit_transform(X)
    t_pca=pca_model_3d.transform(t)

    df1 = pd.DataFrame({
        "x": X_pca_3d[:,0],
        "y": X_pca_3d[:,1],
        "z": X_pca_3d[:,2],
        "class": Y,
        "dataset": "Dataset 1"
    })
    df2 = pd.DataFrame({
        "x": t_pca[:,0],
        "y": t_pca[:,1],
        "z": t_pca[:,2],
        "class": str_target_labels,
        "dataset": "Dataset 2"
    })
    df_all = pd.concat([df1, df2], ignore_index=True)
    fig1 = px.scatter_3d(
        df_all, x="x", y="y", z="z",
        color="class",  # color by class
        symbol="dataset",  # shape by dataset
        symbol_map={"Dataset 1": "circle", "Dataset 2": "cross"},
        color_discrete_sequence=px.colors.qualitative.Dark24,
        opacity=0.8,
        labels={
            "class": "Class Label",
            "dataset": "Source Dataset"
        }
    )
    fig1.for_each_trace(
        lambda trace: trace.update(marker=dict(size=20)) 
        if trace.name.endswith("Dataset 2") else trace.update(marker=dict(size=3))
    )
    fig1.write_html(name)
    model.train()
    return iplot(fig1)

    
def oversampling(X,Y,sampling_strategy):
    # ro_sampler=SMOTE(random_state=42)
    ro_sampler=RandomOverSampler(random_state=42,sampling_strategy=sampling_strategy)
    x_bal,y_bal=ro_sampler.fit_resample(X,Y)
    return x_bal,y_bal

class SolarImgDatasetOneView(Dataset):
    def __init__(self,x,y,aug_transformer,alb=False):
        super(SolarImgDatasetOneView,self).__init__()
        self.imgs=x
        self.classes=y
        self.aug_transform=aug_transformer
        self.alb=alb
    def __len__(self):
        return len(self.classes)
    def __getitem__(self,index):
        pil_img=self.imgs[index]
        # print(t_img.shape)
        if(self.alb):
            aug_img=self.aug_transform(image=pil_img)["image"]
        else:
            aug_img=self.aug_transform(pil_img)
        c=self.classes[index]
        return aug_img,c
        
class SolarImgDataset():
    def __init__(self,x,y,aug_transformer,norm_transformer,alb=False):
        super(SolarImgDataset,self).__init__()
        self.imgs=x
        self.classes=y
        self.aug_transform=aug_transformer
        self.norm_transform=norm_transformer
        self.alb=alb
    def __len__(self):
        return len(self.classes)
    def __getitem__(self,index):
        pil_img=self.imgs[index]
        # print(t_img.shape)
        if(self.alb):
            aug_img=self.aug_transform(image=pil_img)["image"]
            norm_img=self.norm_transform(image=pil_img)["image"]
        else:
            aug_img=self.aug_transform(pil_img)
            norm_img=self.norm_transform(pil_img)
        c=self.classes[index]
        return norm_img,aug_img,c
class DrawImgDataset(Dataset):
    def __init__(self,x,y,train_transformer,test_transformer):
        super(DrawImgDataset,self).__init__()
        self.imgs=x
        self.classes=y
        self.train_transformer=train_transformer
        self.test_transformer=test_transformer
    def __len__(self):
        return len(self.classes)
    def __getitem__(self,index):
        img_PIL=self.imgs[index]
        t_img=self.train_transformer(img_PIL)
        test_img=self.test_transformer(img_PIL)
        
        c=self.classes[index]
        return t_img,test_img,c

class ResnetConvBlocks(nn.Module):
    def __init__(self,in_channels,out_channels,stride,norm,padding=1):
        super(ResnetConvBlocks,self).__init__()
        mid_channel=out_channels//4
        self.conv1x1_1=nn.Conv2d(in_channels=in_channels,
                                 out_channels=mid_channel,
                                 kernel_size=1,stride=1,bias=False)
        self.norm1=norm(mid_channel)
        self.relu1=nn.ReLU(inplace=True)
        
        self.conv3x3=nn.Conv2d(in_channels=mid_channel,out_channels=mid_channel,
                               kernel_size=3,stride=stride,
                               padding=padding,bias=False)
        self.norm2=norm(mid_channel)
        self.relu2=nn.ReLU(inplace=True)
        
        self.conv1x1_2=nn.Conv2d(in_channels=mid_channel,
                                 out_channels=out_channels,
                                 kernel_size=1,
                                 stride=1,bias=False)
        self.norm3=norm(out_channels)
        self.relu3=nn.ReLU(inplace=True)

        self.residual=nn.Identity()
        if(stride!=1 or in_channels != out_channels):
            self.residual=nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm(out_channels)
            )
    def forward(self,x):
        z=self.conv1x1_1(x)
        z=self.norm1(z)
        z=self.relu1(z)

        z=self.conv3x3(z)
        z=self.norm2(z)
        z=self.relu2(z)

        z=self.conv1x1_2(z)
        z=self.norm3(z)

        res_out = self.residual(x)

        z += res_out

        return self.relu3(z)

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, x):
        # x: (N, C, H, W)
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
class ResnetModel(nn.Module):
    def __init__(self,in_channels,norm):
        super(ResnetModel,self).__init__()
        self.conv_7x7 = nn.Conv2d(kernel_size=7,in_channels=in_channels,out_channels=64,stride=2,padding=3,bias=False)
        self.relu_beg = nn.ReLU(inplace=True)
        self.norm_beg = norm(64)
        self.maxpool_3x3 = nn.MaxPool2d(kernel_size=3,stride=2,padding=1)
        
        self.conv2_x=nn.Sequential(
            ResnetConvBlocks(in_channels=64,out_channels=256,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=256,out_channels=256,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=256,out_channels=256,stride=1,norm=norm,padding=1)
        )
        self.conv3_x=nn.Sequential(
            ResnetConvBlocks(in_channels=256,out_channels=512,stride=2,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=512,out_channels=512,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=512,out_channels=512,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=512,out_channels=512,stride=1,norm=norm,padding=1),
        )
        self.conv4_x=nn.Sequential(
            ResnetConvBlocks(in_channels=512,out_channels=1024,stride=2,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=1024,out_channels=1024,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=1024,out_channels=1024,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=1024,out_channels=1024,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=1024,out_channels=1024,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=1024,out_channels=1024,stride=1,norm=norm,padding=1)
        )
        self.conv5_x=nn.Sequential(
            ResnetConvBlocks(in_channels=1024,out_channels=2048,stride=2,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=2048,out_channels=2048,stride=1,norm=norm,padding=1),
            ResnetConvBlocks(in_channels=2048,out_channels=2048,stride=1,norm=norm,padding=1),
        )

        self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.flatten=nn.Flatten(1)
        self.fc = nn.Linear(2048,1000)
    def forward(self,x):
        z=self.conv_7x7(x)
        z=self.norm_beg(z)
        z=self.relu_beg(z)
        z=self.maxpool_3x3(z)

        z=self.conv2_x(z)
        z=self.conv3_x(z)
        z=self.conv4_x(z)
        z=self.conv5_x(z)

        z=self.avgpool(z)
        z=self.flatten(z)
        return self.fc(z)
        
class EqualSamplerClassifier(Sampler):
    def __init__(self, labels, classes_num, min_class=6,test_mode=False):
        self.epoch = 0
        self.classes_num = int(classes_num)
        self.min_class = int(min_class)
        self.test_mode=test_mode
        labels = np.asarray(labels)
        self.class_idx_list = [[] for _ in range(self.classes_num)]
        for i, label in enumerate(labels):
            lbl = int(label)
            if lbl < 0 or lbl >= self.classes_num:
                raise ValueError(f"Label {lbl} out of range 0..{self.classes_num-1}")
            self.class_idx_list[lbl].append(i)

        for c, lst in enumerate(self.class_idx_list):
            if len(lst) == 0:
                raise ValueError(f"Class {c} has no samples.")

        self.samples_len = max(len(x) for x in self.class_idx_list) * len(self.class_idx_list)
        self.classes_ptr = [0 for _ in range(self.classes_num)]
        self.classes_lens = [len(x) for x in self.class_idx_list]
        self.unique_class_ptr = 0

    def __iter__(self):
        produced = 0
        per_class_lists = [lst.copy() for lst in self.class_idx_list]
        if(not self.test_mode):
            for lst in per_class_lists:
                random.shuffle(lst)

        class_order = list(range(self.classes_num))
        if(not self.test_mode):
            random.shuffle(class_order)
        order_ptr = 0

        class_ptrs = [0 for _ in range(self.classes_num)]
        class_lens = [len(lst) for lst in per_class_lists]

        block_pos = 0
        current_block = None

        while produced < self.samples_len:
            if block_pos == 0:
                cls = class_order[order_ptr]
                order_ptr += 1
                if order_ptr == self.classes_num:
                    order_ptr = 0
                    if(not self.test_mode):
                        random.shuffle(class_order)

                current_block = []
                for _ in range(self.min_class):
                    idx = per_class_lists[cls][class_ptrs[cls]]
                    current_block.append(idx)
                    class_ptrs[cls] = (class_ptrs[cls] + 1) % class_lens[cls]
                    if class_ptrs[cls] == 0:
                        if(not self.test_mode):
                            random.shuffle(per_class_lists[cls])

                yield current_block[0]
            else:
                yield current_block[block_pos]

            block_pos += 1
            if block_pos == self.min_class:
                block_pos = 0
            produced += 1

    def __len__(self):
        return self.samples_len

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        
class KPositivesBatchSampler(Sampler[List[int]]):

    def __init__(
        self,
        labels,
        batch_size,
        K = 6,
        anchors_per_batch = None,
        drop_last = True,
        seed = 0,
        min_class_per_batch=2
    ):
        self.labels = labels
        self.searchable_labels=labels
        self.n = len(self.labels)
        self.K = int(K)
        self.drop_last = drop_last
        self.rng = random.Random(seed)
        
        if anchors_per_batch is None:
            anchors_per_batch = max(1, batch_size // (self.K + 1))
        self.anchors_per_batch = anchors_per_batch
        self.batch_size = anchors_per_batch * (self.K + 1)

        self.class_to_idxs = defaultdict(list)
        for idx, c in enumerate(self.labels):
            self.class_to_idxs[c].append(idx)
        self.classes = list(self.class_to_idxs.keys())

        self.all_idxs = list(range(self.n))
        self.min_class_per_batch=min_class_per_batch
    def __len__(self):
        num_anchors_total = len(self.all_idxs)
        num_batches = num_anchors_total // self.anchors_per_batch
        return num_batches if self.drop_last else (num_batches + (num_anchors_total % self.anchors_per_batch != 0))

    def __iter__(self) -> Iterator[List[int]]:
        self.rng.shuffle(self.all_idxs)

        ptr = 0
        while ptr < self.n:
            anchors = self.all_idxs[ptr : ptr + self.anchors_per_batch]
            if len(anchors) < self.anchors_per_batch and self.drop_last:
                break
            classes_in_batch=self.searchable_labels[anchors]
            unique_classes=np.unique(classes_in_batch)
            if(len(unique_classes)<self.min_class_per_batch):
                replace_this_class=unique_classes[0]
                missing_classes=[i for i in range(len(self.classes)) if i not in classes_in_batch]
                self.rng.shuffle(missing_classes)
                needed_missing_classes=missing_classes[:self.min_class_per_batch-len(unique_classes)]
                # print(classes_in_batch)
                for missing_class in needed_missing_classes:
                    missing_index=np.random.choice(self.class_to_idxs[missing_class])
                    replaceable_indices=[j for j,a in enumerate(anchors) if self.labels[a] == replace_this_class]
                    replcaeable_index=np.random.choice(replaceable_indices)
                    # print(replaceable_indices)
                    anchors[replcaeable_index]=missing_index
                    
            batch = []
            for a in anchors:
                a_lbl = self.labels[a]
                pool = self.class_to_idxs[a_lbl]
                # print(self.class_to_idxs)
                candidates = [j for j in pool if j != a]
                # print(candidates)
                if len(candidates) >= self.K:
                    pos = np.random.choice(candidates, self.K,replace=False).tolist()
                else:
                    base = candidates if candidates else pool 
                    pos = np.random.choice(base,base, self.K, replace=True).tolist()

                batch.append(a)
                batch.extend(pos)

            ptr += self.anchors_per_batch

            if len(batch) == self.batch_size or not self.drop_last:
                yield batch[: self.batch_size]

class RandomContrast:
    def __init__(self, lower=0.5, upper=1.5):
        self.lower = lower
        self.upper = upper
    def __call__(self, img):
        factor = random.uniform(self.lower, self.upper)
        return TVF.adjust_contrast(img, factor)
class AddGaussianNoise:
    def __init__(self, mean=0, std=0.02,bounds=(0.,1.)):
        self.mean=mean
        self.std=std
        self.bounds=bounds
    def __call__(self,img):
        return (img+torch.normal(mean=self.mean, std=self.std, size=img.shape)).clamp(*self.bounds)

class ModelTargets:
    def __init__(self,class_count,
                 emb_size,
                 lr=0.0001,
                 temp= 0.07,
                 epochs=100,
                 with_mask=False):
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.targets=nn.Parameter(torch.randn(class_count,emb_size,device=self.device))
        # self.normilize_target()
        # print(self.targets)
        self.optimizer=torch.optim.AdamW([self.targets], lr=lr,weight_decay=0)
        self.class_count=class_count
        self.emb_size=emb_size
        self.temp=temp
        self.epochs=epochs
        self.with_mask=with_mask
    def normilize_target(self):
        with torch.no_grad():
            self.targets.div_(self.targets.norm(dim=1,keepdim=True)+1e-8)
    def train(self):
        for ep in tqdm(range(self.epochs)):
            x_norm=F.normalize(self.targets,dim=1)
            self.optimizer.zero_grad()
            loss=self.get_loss(x_norm)
            loss.backward()
            self.optimizer.step()
            # print(self.targets)
            if (ep+1) % 1000 == 0 :
                print(f"epochs : {ep} , loss : {loss.item()}")
        self.opt_targets=x_norm

    def get_loss(self,x_norm):
        regular_simplex_matrix=torch.matmul(x_norm,x_norm.T) # C,C
        regular_simplex_matrix/=self.temp
        regular_simplex_matrix=torch.exp(regular_simplex_matrix)
        if(self.with_mask):
            mask=torch.eye(self.class_count, dtype=bool,device=self.device)
            regular_simplex_matrix=regular_simplex_matrix*(~mask)
        regular_simplex_matrix=regular_simplex_matrix.sum(dim=1)
        log_regular_simplex_matrix=torch.log(regular_simplex_matrix)
        return log_regular_simplex_matrix.mean()
    def save(self):
        np.save('optimal_c{}_d{}.npy'.format(self.class_count,self.emb_size),
                self.opt_targets.detach().cpu().numpy())

def fix_imbalanced_dataset(percentage,X_train,Y_train,ch=3):
    
    counter = Counter(Y_train)
    max_count=max(counter.values())
    sampling_strategy={cls: int(max_count*percentage) for cls in counter}
    sampling_strategy[0]=max_count
    
    
    x_train,y_train=oversampling(X_train.reshape(-1,40*24*ch),Y_train,sampling_strategy)
    print(Counter(Y_train))
    if(ch==1):
        x_train=x_train.reshape(-1,40,24)
    else:
        x_train=x_train.reshape(-1,40,24,ch)
    return x_train,y_train



class TargetedContrastiveVisualizer:

    def __init__(self,target_embeddings,target_labels, save_dir: str = "targeted_contrastive_viz"):

        self.save_dir = save_dir
        self.epoch_data = []
        self.dimension_reducers = {}
        self.target_embeddings=F.normalize(torch.from_numpy(target_embeddings),dim=1).numpy()
        self.target_labels=target_labels
        os.makedirs(save_dir, exist_ok=True)
        
    def add_epoch_data(self, 
                       anchor_embeddings: np.ndarray,
                       anchor_labels: Optional[np.ndarray] = None,
                       metadata: Optional[Dict[str, Any]] = None,
                       epoch: int = None):

        # Convert tensors to numpy if needed
        if isinstance(anchor_embeddings, torch.Tensor):
            anchor_embeddings = anchor_embeddings.cpu().detach().numpy()
        
        if anchor_labels is not None and isinstance(anchor_labels, torch.Tensor):
            anchor_labels = anchor_labels.cpu().detach().numpy()
            
        epoch_num = len(self.epoch_data) if epoch is None else epoch
        
        self.epoch_data.append({
            'epoch': epoch_num,
            'anchor_embeddings': F.normalize(torch.from_numpy(anchor_embeddings),dim=1).numpy(),
            'target_embeddings': self.target_embeddings,
            'anchor_labels': anchor_labels,
            'target_labels': self.target_labels,
            'metadata': metadata or {}
        })
        
    def fit_dimensionality_reducers(self, methods: List[str] = ['pca', 'tsne']):
        all_embeddings = []
        for data in self.epoch_data:
            all_embeddings.append(data['anchor_embeddings'])
            all_embeddings.append(data['target_embeddings'])
        all_embeddings = np.vstack(all_embeddings)
        
        for method in methods:
            print(f"Fitting {method.upper()}...")
            
            reducer = PCA(n_components=3)
            reducer.fit(all_embeddings)
            self.dimension_reducers['pca'] = reducer
            
            # Transform all epochs
            for data in self.epoch_data:
                data['anchor_pca'] = reducer.transform(data['anchor_embeddings'])
                data['target_pca'] = reducer.transform(data['target_embeddings'])
                    
    def create_targeted_interactive_plot(self, 
                                       method: str = 'pca',
                                       anchor_point_size: int = 6,
                                       target_point_size: int = 10,
                                       anchor_opacity: float = 0.7,
                                       target_opacity: float = 0.9) -> str:
        # Fit dimensionality reduction if not done
        if f'anchor_{method}' not in self.epoch_data[0]:
            self.fit_dimensionality_reducers([method])
        
        fig = go.Figure()
        
        # Add traces for each epoch
        for i, data in enumerate(self.epoch_data):
            anchor_key = f'anchor_{method}'
            target_key = f'target_{method}'
            
            if anchor_key not in data or target_key not in data:
                continue
                
            anchor_embeddings = data[anchor_key]
            target_embeddings = data[target_key]
            anchor_labels = data['anchor_labels']
            target_labels = data['target_labels']
            epoch = data['epoch']
            
            # Color anchors by their labels
            if anchor_labels is not None:
                anchor_colors = anchor_labels
                unique_labels = np.unique(anchor_labels)
                n_colors = len(unique_labels)
            else:
                anchor_colors = [0] * len(anchor_embeddings)
                unique_labels = [0]
                n_colors = 1
            
            # Create hover text for anchor points
            anchor_hover = []
            for j in range(len(anchor_embeddings)):
                text = f"<b>ANCHOR POINT</b><br>"
                text += f"Epoch: {epoch}<br>"
                text += f"Point ID: {j}<br>"
                if anchor_labels is not None:
                    text += f"Class: {anchor_labels[j]}<br>"
                text += f"PC1: {anchor_embeddings[j, 0]:.3f}<br>"
                text += f"PC2: {anchor_embeddings[j, 1]:.3f}<br>"
                text += f"PC3: {anchor_embeddings[j, 2]:.3f}<br>"
                for key, value in data['metadata'].items():
                    if isinstance(value, (int, float)):
                        text += f"{key}: {value:.4f}<br>"
                anchor_hover.append(text)
            
            # Add anchor points (circles)
            fig.add_trace(go.Scatter3d(
                x=anchor_embeddings[:, 0],
                y=anchor_embeddings[:, 1],
                z=anchor_embeddings[:, 2],
                mode='markers',
                marker=dict(
                    size=anchor_point_size,
                    color=anchor_colors,
                    colorscale='viridis',
                    showscale=True if i == 0 else False,  # Only show colorbar once
                    opacity=anchor_opacity,
                    symbol='circle',
                    line=dict(width=1, color='white')
                ),
                text=anchor_hover,
                hoverinfo='text',
                name=f'Anchors E{epoch}',
                legendgroup=f'epoch_{epoch}',
                visible=True if i == 0 else False
            ))
            
            # Color targets by their labels (if available) or use different color scheme
            if target_labels is not None:
                target_colors = target_labels
                target_colorscale = 'plasma'
            else:
                target_colors = [epoch] * len(target_embeddings)
                target_colorscale = 'reds'
            
            # Create hover text for target points
            target_hover = []
            for j in range(len(target_embeddings)):
                text = f"<b>TARGET POINT</b><br>"
                text += f"Epoch: {epoch}<br>"
                text += f"Target ID: {j}<br>"
                if target_labels is not None:
                    text += f"Target Class: {target_labels[j]}<br>"
                text += f"PC1: {target_embeddings[j, 0]:.3f}<br>"
                text += f"PC2: {target_embeddings[j, 1]:.3f}<br>"
                text += f"PC3: {target_embeddings[j, 2]:.3f}<br>"
                for key, value in data['metadata'].items():
                    if isinstance(value, (int, float)):
                        text += f"{key}: {value:.4f}<br>"
                target_hover.append(text)
            
            # Add target points (crosses)
            fig.add_trace(go.Scatter3d(
                x=target_embeddings[:, 0],
                y=target_embeddings[:, 1],
                z=target_embeddings[:, 2],
                mode='markers',
                marker=dict(
                    size=target_point_size,
                    color=target_colors,
                    colorscale=target_colorscale,
                    showscale=False,
                    opacity=target_opacity,
                    symbol='x',  # Cross marker for targets
                    line=dict(width=2, color='black')
                ),
                text=target_hover,
                hoverinfo='text',
                name=f'Targets E{epoch}',
                legendgroup=f'epoch_{epoch}',
                visible=True if i == 0 else False
            ))
        
        # Create slider steps (each step shows both anchors and targets for that epoch)
        steps = []
        for i, data in enumerate(self.epoch_data):
            visibility = [False] * (len(self.epoch_data) * 2)  # 2 traces per epoch
            visibility[i * 2] = True      # Anchor trace
            visibility[i * 2 + 1] = True  # Target trace
            
            step = dict(
                method="update",
                args=[{"visible": visibility},
                      {"title": f"Targeted Contrastive Learning - Epoch {data['epoch']}<br>"
                               f"<span style='color:blue'>●</span> Anchor Points  "
                               f"<span style='color:red'>✕</span> Target Points"}],
                label=f"Epoch {data['epoch']}"
            )
            steps.append(step)
        
        # Add slider
        sliders = [dict(
            active=0,
            currentvalue={"prefix": "Epoch: "},
            pad={"t": 50},
            steps=steps
        )]
        
        # Update layout
        variance_info = ""
        if method == 'pca' and 'pca' in self.dimension_reducers:
            var_ratio = self.dimension_reducers['pca'].explained_variance_ratio_
            variance_info = f"<br><sub>PC1: {var_ratio[0]:.1%}, PC2: {var_ratio[1]:.1%}, PC3: {var_ratio[2]:.1%} explained variance</sub>"
        
        fig.update_layout(
            title=f"Targeted Supervised Contrastive Learning Evolution ({method.upper()}){variance_info}<br>"
                  f"<span style='color:blue; font-size:16px'>●</span> Anchor Points  "
                  f"<span style='color:red; font-size:16px'>✕</span> Target Points",
            scene=dict(
                xaxis_title=f'{method.upper()} Component 1',
                yaxis_title=f'{method.upper()} Component 2',
                zaxis_title=f'{method.upper()} Component 3',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
                aspectmode='cube'
            ),
            sliders=sliders,
            height=800,
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="rgba(0,0,0,0.2)",
                borderwidth=1
            )
        )
        output_path = os.path.join(self.save_dir, f'targeted_contrastive_{method}.html')
        fig.write_html(output_path)
        print(f"Targeted contrastive plot saved to: {output_path}")
        
        return output_path
    
    def create_all_methods_plot(self, methods: List[str] = ['pca', 'tsne']) -> Dict[str, str]:

        missing_methods = []
        for method in methods:
            if f'anchor_{method}' not in self.epoch_data[0]:
                missing_methods.append(method)
        
        if missing_methods:
            self.fit_dimensionality_reducers(missing_methods)

        plot_paths = {}
        for method in methods:
            try:
                path = self.create_targeted_interactive_plot(method=method)
                plot_paths[method] = path
            except Exception as e:
                print(f"Could not create plot for {method}: {e}")
        
        return plot_paths



def save_total_report(training_params,full_class_report,train_metrics,test_metrics,extra=None,base_folder="working"):
    name_string=""
    for param in training_params["contrastive"]:
        value=training_params["contrastive"][param]
        name_string+=f"{param}:{value}-"
    for param in training_params["classification"]:
        value=training_params["classification"][param]
        name_string+=f"{param}:{value}-"
    if(extra):
        with open(os.path.join(base_folder,"extra.txt"),"w") as f : 
            f.write(extra)
    best_train_metrics,last_train_metrics=train_metrics.return_last_and_best_results()
    best_test_metrics,last_test_metrics=test_metrics.return_last_and_best_results()
    with open(os.path.join(base_folder,'full_class_report.pkl'), 'wb') as f:
        pickle.dump(full_class_report, f)
    with open(os.path.join(base_folder,'best_train_metrics.pkl'), 'wb') as f:
        pickle.dump(best_train_metrics, f)
    with open(os.path.join(base_folder,'last_train_metrics.pkl'), 'wb') as f:
        pickle.dump(last_train_metrics, f)
    with open(os.path.join(base_folder,'best_test_metrics.pkl'), 'wb') as f:
        pickle.dump(best_test_metrics, f)
    with open(os.path.join(base_folder,'last_test_metrics.pkl'), 'wb') as f:
        pickle.dump(last_test_metrics, f)

    with open(os.path.join(base_folder,'training_params.pkl'), 'wb') as f:
        pickle.dump(training_params, f)
    return name_string[0:90]

class ContrastiveMetrics:
    def __init__(self,emb_size,k):
        self.emb_size=emb_size
        self.k=k
        self.history={"U":[],"A":[],"UK":[]}
        self.epoch_history={"U":[],"A":[],"UK":[]}
    @torch.no_grad()
    def find_class_centeroids(self,logits,labels,class_count):
        uniq, inv = labels.unique(sorted=True, return_inverse=True)
        labels_mapped = inv.long()  
        class_count = uniq.numel()
        
        sums = torch.zeros((class_count, self.emb_size),
                       device=logits.device,
                       dtype=logits.dtype)
        sums=sums.index_add(0,labels_mapped,logits)
        centroids=F.normalize(sums,p=2,dim=1,eps=1e-12)
        return centroids
    @torch.no_grad()
    def intra_class_alighnment(self,v,labels):
        current_classes = labels.unique()
        v=F.normalize(v,dim=1)
        scores = []
        for c in current_classes : 
            v_c = v[labels==c].float()
            d2 = torch.cdist(v_c,v_c,p=2)
            scores.append(d2.mean())
        return torch.stack(scores).mean()

    @torch.no_grad()
    def inter_class_uniformity(self,v,labels):
        current_classes = torch.unique(labels)
        v=F.normalize(v,dim=1)
        centers=self.find_class_centeroids(v,labels,len(current_classes)).float()
        d2 = torch.cdist(centers,centers,p=2)
        u = d2.sum() / (d2.shape[0]*(d2.shape[0]-1))
        return u
    @torch.no_grad()
    def neighborhood_uniformity(self,v,labels):
        v=F.normalize(v,dim=1)
        C = len(torch.unique(labels))
        centers=self.find_class_centeroids(v,labels,C).float()
        k = min(self.k, C - 1)
        d2 = torch.cdist(centers, centers, p=2)
        d2.fill_diagonal_(float('inf'))
        topk_vals,_= torch.topk(d2, k=k, largest=False, dim=1)
        uk = topk_vals.mean() 
        return uk
    @torch.no_grad()
    def calaculate_all_metrics(self,v,labels):
        Uk=self.neighborhood_uniformity(v,labels)
        A=self.intra_class_alighnment(v,labels)
        U=self.inter_class_uniformity(v,labels)
        self.history["UK"]+=[Uk.cpu().detach().item()]
        self.history["A"]+=[A.cpu().detach().item()]
        self.history["U"]+=[U.cpu().detach().item()]
        return self.history["A"][-1] , self.history["U"][-1], self.history["UK"][-1]
    def add_epoch_mean(self,U,UK,A):
        self.epoch_history["UK"]+=[UK]
        self.epoch_history["A"]+=[A]
        self.epoch_history["U"]+=[U]
    def return_last_and_best_results(self):
        best={
            "UK":[np.max(self.epoch_history["UK"]),np.argmax(self.epoch_history["UK"])],
            "U":[np.max(self.epoch_history["U"]),np.argmax(self.epoch_history["U"])],
            "A":[np.max(self.epoch_history["A"]),np.argmax(self.epoch_history["A"])],
        }
        last={
            "UK":self.epoch_history["UK"][-1],
            "U":self.epoch_history["U"][-1],
            "A":self.epoch_history["A"][-1]
        }
        return best,last

def zip_dir(directory = os.curdir, file_name = 'directory.zip'):

    os.chdir(directory)
    zip_ref = zipfile.ZipFile(file_name, mode='w')
    for folder, _, files in os.walk(directory):
        for file in files:
            if file_name in file:
                pass
            else:
                zip_ref.write(os.path.join(folder, file))

    return FileLink(file_name)





