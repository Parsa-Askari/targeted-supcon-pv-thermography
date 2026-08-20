import torch
from sklearn.metrics import (
    balanced_accuracy_score , 
    f1_score
)
import numpy as np
from tqdm.auto import tqdm
import copy


def predict(model,x):
    logits= model(x)
    preds=logits.argmax(dim=1)
    pred_labels=preds.tolist()
    return pred_labels

def evaluate(model,dataloader,device,criterion,warmup,ep,with_acc=False,test_metrics=None):
    model.eval()
    total_loss, total_correct = 0.0, 0
    pred_labels=[]
    true_labels=[]
    loss_history=[]
    supcon_loss_epoch= []
    target_loss_epoch= []
    f1_macro=0
    avg_target_loss=0
    avg_supcon_loss=0
    # with open("test_loss_logs.txt","a") as f :
    #     f.write("epoch :"+str(ep)+"\n")
    with torch.no_grad():
        for n_imgs,a_imgs,labels in dataloader:
            n_imgs,a_imgs,labels= n_imgs.to(device),a_imgs.to(device),labels.to(device)
                
            # imgs = torch.cat([n_imgs, a_imgs], dim=0)
            imgs = torch.cat([n_imgs, a_imgs], dim=0)
            labels = torch.cat([labels,labels],dim=0)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                logits=model(imgs)
            b_size=n_imgs.shape[0]
            if(with_acc):
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss= criterion(logits[:b_size],labels[:b_size])
            else:
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss, supcon_loss , target_loss = criterion(logits,labels,warmup=warmup,part="test")
                supcon_loss_epoch+=[supcon_loss.item()]
                target_loss_epoch+=[target_loss.item()]
            if(test_metrics):
                test_metrics.calaculate_all_metrics(logits.detach()[:b_size],labels[:b_size])
            
            if(with_acc):
                preds=logits.argmax(dim=1)
                true_labels+=labels.tolist()
                pred_labels+=preds.tolist()
                
            loss_history+=[loss.item()]
            

        avg_loss = np.mean(loss_history)
        
        acc=0
        if(with_acc==True):

            acc=balanced_accuracy_score(true_labels,pred_labels)
            f1_macro=f1_score(true_labels, pred_labels, average='macro')
            print(f"TEST => loss: {avg_loss:.4f}, acc: {acc:.4%}, f1 macro : {f1_macro:.4%}")
        else:
            avg_target_loss = np.mean(target_loss_epoch)
            avg_supcon_loss = np.mean(supcon_loss_epoch)
            print(f"TEST => loss: {avg_loss:.4f} , t loss : {avg_target_loss} , s loss : {avg_supcon_loss}")
        # f1=f1_score(true_labels,pred_labels)
        if(test_metrics):
            UK=np.mean(test_metrics.history["UK"][ep*len(dataloader):])
            U=np.mean(test_metrics.history["U"][ep*len(dataloader):])
            A=np.mean(test_metrics.history["A"][ep*len(dataloader):])
            test_metrics.add_epoch_mean(UK=UK,U=U,A=A)
            print(f"UK {UK} - U {U} - A {A}")
        return acc,f1_macro,avg_loss,avg_supcon_loss,avg_target_loss
def trainer(
    model,
    dataloader,
    test_dataloader,
    optimizer,
    scheduler,
    criterion,
    num_epochs = 30,
    device = "cuda" if torch.cuda.is_available() else "cpu",
    stop_at_acc=1,
    with_acc=False,
    return_best=True,
    warm_up_epochs=10,
    visualizer=None,
    train_metrics=None,
    test_metrics=None
):
    model.to(device)

    min_test_loss=float("inf")
    max_test_f1 = 0.0
    best_ep=0
    best_model_params = copy.deepcopy(model.state_dict())
    w_flag=1
    print("warmup started")
    print("="*50)
    scaler = torch.amp.GradScaler(device="cuda")
    full_loss_history= {
        "train":{"t_loss":[],"s_loss":[],"loss":[]},
        "test":{"t_loss":[],"s_loss":[],"loss":[]}
    }
    loss_history= []
    for epoch in tqdm(range(0, num_epochs)):
        model.train()
        total_loss, total_correct=0.0,0
        pred_labels=[]
        true_labels=[]
        loss_history=[]
        logits_list=[]
        supcon_loss_epoch= []
        target_loss_epoch= []
        # with open("train_loss_logs.txt","a") as f :
        #     f.write("epoch :"+str(epoch)+"\n")
        for n_imgs,a_imgs,labels in tqdm(dataloader):
            n_imgs,a_imgs,labels= n_imgs.to(device),a_imgs.to(device),labels.to(device)
            # print(Counter(labels.cpu().detach().numpy()))
            # print(imgs.shape)
            optimizer.zero_grad()
            
            imgs = torch.cat([n_imgs, a_imgs], dim=0)
            labels = torch.cat([labels,labels],dim=0)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                logits=model(imgs)
            
            b_size=n_imgs.shape[0]
            
            if(with_acc):
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    loss= criterion(logits[:b_size],labels[:b_size])
                warmup=False
            else:
                if(epoch<warm_up_epochs):
                    warmup=True
                    with torch.amp.autocast("cuda",dtype=torch.float16):
                        loss, supcon_loss , target_loss= criterion(logits,labels,warmup=True,part="train")
                else:
                    if(w_flag==1):
                        print("warmup finished")
                        w_flag=0
                        warmup_model=copy.deepcopy(model)
                    warmup=False
                    with torch.amp.autocast("cuda",dtype=torch.float16):
                        loss, supcon_loss , target_loss = criterion(logits,labels,warmup=False,part="train")
                supcon_loss_epoch += [supcon_loss.detach().cpu().item()]
                target_loss_epoch += [target_loss.detach().cpu().item()]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if(train_metrics):
                train_metrics.calaculate_all_metrics(logits.detach()[:b_size],labels[:b_size])
            if(visualizer):
                true_labels+=[labels.cpu().detach().numpy()[:b_size]]
                logits_list+=[logits.cpu().detach().numpy()[:b_size]]
            if(with_acc):
                preds=logits.argmax(dim=1)
                pred_labels+=preds.tolist()
                true_labels+=labels.cpu().detach().tolist()
                
            loss_history+=[loss.detach().cpu().item()]
            
            # total_correct+=(logits.argmax(dim=1)==labels).sum().item()
        if(visualizer):
            visualizer.add_epoch_data(
                anchor_embeddings=np.concatenate(logits_list,axis=0),
                anchor_labels=np.concatenate(true_labels,axis=0),
                # metadata=metadata,
                epoch=epoch
            )

        with torch.no_grad():
            for param_group in optimizer.param_groups:
                current_lr=param_group['lr']
        if(scheduler):
            scheduler.step()
            
        avg_loss=np.mean(loss_history)
        
        
        train_report=f"Epoch {epoch:02d}  \nTRAIN => loss: {avg_loss:.4f} "
        if(with_acc):
            acc=balanced_accuracy_score(true_labels,pred_labels)
            f1_macro=f1_score(true_labels, pred_labels, average='macro')
            train_report+=f" - acc: {acc:.4%} - f1 macro : {f1_macro:.4%} - lr: {current_lr}"
        else:
            avg_target_loss = np.mean(target_loss_epoch)
            avg_supcon_loss = np.mean(supcon_loss_epoch)
            train_report+=f" - t loss : {avg_target_loss} - s loss : {avg_supcon_loss} - lr: {current_lr}"
        if(train_metrics):
            UK=np.mean(train_metrics.history["UK"][epoch*len(dataloader):])
            U=np.mean(train_metrics.history["U"][epoch*len(dataloader):])
            A=np.mean(train_metrics.history["A"][epoch*len(dataloader):])
            train_metrics.add_epoch_mean(UK=UK,U=U,A=A)
            train_report+=f"\nUK {UK} - U {U} - A {A}"
        
        # acc= total_correct/len(dataloader.dataset)
        
        # f1=f1_score(true_labels,pred_labels)
        print(train_report)

        test_acc,test_f1,test_loss,test_supcon_loss,test_target_loss=evaluate(
            model,
            test_dataloader,
            device,
            criterion,
            with_acc=with_acc,
            warmup=warmup,
            ep=epoch,
            test_metrics=test_metrics
        )
        if(not with_acc):
            full_loss_history["train"]["t_loss"]+=[avg_target_loss]
            full_loss_history["train"]["s_loss"]+=[avg_supcon_loss]
            full_loss_history["train"]["loss"]+=[avg_loss]
            
            full_loss_history["test"]["t_loss"]+=[test_target_loss]
            full_loss_history["test"]["s_loss"]+=[test_supcon_loss]
            full_loss_history["test"]["loss"]+=[test_loss]
        
        if(return_best and test_f1>max_test_f1):
            max_test_f1=test_f1
            best_model_params = copy.deepcopy(model.state_dict())
            best_ep=epoch
        if(test_acc>=stop_at_acc):
            break
    print(f"best Ecpoch :{best_ep} - best Loss :{min_test_loss}")
    if(visualizer):
        visualizer.create_all_methods_plot(['pca'])
    if(return_best):
        model.load_state_dict(best_model_params)
    if(with_acc):
        return model
    if(num_epochs-warm_up_epochs==0):
        return model,None
    return model,warmup_model,full_loss_history

