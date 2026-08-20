import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

class TSCLoss_8(nn.Module):
    def __init__(self,class_count,
                 emb_size,
                 targets,
                 temp=0.07,
                 lambda_=0.5,
                 c_ratio=0.9,
                 k=6,
                 unbiased = True,
                 log=False,
                 ce_weights=None,
                 hung=True,
                ):
        super().__init__()
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.class_count=class_count
        self.emb_size=emb_size
        self.temp=temp
        self.lambda_=lambda_
        self.c_ratio=c_ratio
        self.unbiased=unbiased
        self.targets=F.normalize(targets.to(self.device),dim=1, eps=1e-12)
        self.centroids=F.normalize(torch.randn(class_count,emb_size,device=self.device),dim=1)
        self.register_buffer("mapping",torch.empty(self.class_count,dtype=torch.long,device=self.device))
        self.target_history=[]
        self.k=k
        self.log=log
        self.hung=hung
        if(ce_weights!=None):
            self.ce_weights=ce_weights.to(self.device)
        if(not self.hung):
            self.mapping[torch.arange(class_count,device=self.device)]=torch.arange(class_count,device=self.device)
    def forward(self,logits,labels,warmup=False,part="train"):
        """
        targets : C x D
        logits : B*2 x D
        labels : B*2
        """
        v=F.normalize(logits,p=2,dim=1,eps=1e-12)
        if((not warmup) and part=="train" and self.hung):
            print("lmao")
            with torch.no_grad():
                labels_flat=labels.view(-1)
                present = labels_flat.unique()
                class_centroids=self.find_class_centeroids(v,labels_flat) # C x D
    
                new = class_centroids[present]
                old = self.centroids[present]
                self.centroids[present] = F.normalize((old*self.c_ratio)+((1-self.c_ratio)*new),dim=1, eps=1e-12)
                
                dist=torch.matmul(self.centroids,self.targets.T)
                dist=dist.detach().cpu().numpy()
                class_indices,target_indices=linear_sum_assignment(-dist)
                self.target_history+=[str(target_indices)]
                 ## Get the Best Target Mapping
                self.mapping[torch.as_tensor(class_indices, device=self.device)] = torch.as_tensor(target_indices, device=self.device)
        
        labels=labels.view(-1,1)
        B=labels.shape[0]
        
        eq_mask= torch.eq(labels,labels.T).to(self.device)
        self_mask = torch.eye(B, device=v.device, dtype=torch.bool)  #2B x 2B
        full_mask= eq_mask  & (~self_mask)
        
        sim_mat= torch.matmul(v,v.T)/self.temp # 2B x 2B
        target_sim_mat=torch.matmul(v,self.targets.T)/self.temp # 2B x C
        
        ## Build The Denominator 
        if(warmup):
            den_logits=sim_mat.masked_fill(self_mask , float('-inf'))
            if(self.unbiased):
                den_logits = den_logits.masked_fill(eq_mask , float('-inf'))
                self_term = sim_mat.diag()
                log_denom = torch.logsumexp(den_logits, dim=1) # 2B
                log_denom = torch.logaddexp(log_denom, self_term)
            else:
                log_denom = torch.logsumexp(den_logits, dim=1)
        else:
            target_mask = torch.zeros((B, self.class_count), device=v.device, dtype=torch.bool)
            t_idx = self.mapping[labels.squeeze(1)]
            target_mask[torch.arange(B, device=v.device), t_idx] = True
            
            sim_denom = sim_mat.masked_fill(self_mask , float('-inf'))
            if(self.unbiased):
                sim_denom = sim_denom.masked_fill(eq_mask , float('-inf'))
                targ_denom = target_sim_mat.masked_fill(target_mask, float('-inf'))
                den_logits = torch.cat([sim_denom,targ_denom],dim=1)
                self_term = sim_mat.diag()
                log_denom = torch.logsumexp(den_logits, dim=1) # 2B
                log_denom = torch.logaddexp(log_denom, self_term)
            else:
                den_logits = torch.cat([sim_denom,target_sim_mat],dim=1)
                log_denom = torch.logsumexp(den_logits, dim=1)

        k_pos=self.k
        
        half = B // 2
        row_idx = torch.arange(B, device=self.device)
        paired_col = row_idx.clone()
        paired_col[:half] += half
        paired_col[half:] -= half
        paired_mask = torch.zeros_like(sim_mat, dtype=torch.bool)
        paired_mask[row_idx, paired_col] = True
        
        scores = torch.rand_like(sim_mat) 
        eligible_mask = full_mask & (~paired_mask)  
        scores.masked_fill_(~eligible_mask.bool(), float('-inf'))   
        vals,idx_k = scores.topk(k_pos, dim=1) # 2B x K
        valid = torch.isfinite(vals)
        
        k_mask=torch.zeros_like(sim_mat,dtype=torch.bool).to(self.device) # 2B x 2B
        row_idx = torch.arange(B, device=self.device).unsqueeze(1).expand_as(idx_k)
        
        k_mask[row_idx[valid], idx_k[valid]] = True
        pos_mask_total = paired_mask | k_mask

        k_each=k_mask.sum(1)
        
        k_pos_vecs = sim_mat #2B x 2B

        supcon_loss=((k_pos_vecs - log_denom.unsqueeze(1))*pos_mask_total.float()).sum(1)/(k_each+1)

        # Target Loss
        if not warmup:
            tgt_logit = (target_sim_mat.gather(1,t_idx.view(-1,1)).squeeze(1))
            target_loss=(tgt_logit - log_denom)/(k_each+1)

            # target_mse_loss = F.mse_loss(self.targets[t_idx],logits)

            total_loss= supcon_loss + (self.lambda_*target_loss) # - target_mse_loss
        else:
            total_loss = supcon_loss
        if(self.ce_weights!=None):
            w = torch.gather(self.ce_weights,0,labels.reshape(-1))
            total_loss=total_loss*w
        return -total_loss.mean()
    def find_class_centeroids(self,logits,labels):
        sums=torch.zeros((self.class_count,self.emb_size),device=self.device)
        sums=sums.index_add(0,labels,logits)
        centroids=F.normalize(sums,p=2,dim=1,eps=1e-12)
        return centroids

class TSCLoss_9(nn.Module):
    def __init__(self,class_count,
                 emb_size,
                 targets,
                 temp=0.07,
                 lambda_=0.5,
                 c_ratio=0.9,
                 k=6,
                 unbiased = True,
                 log=False,
                 ce_weights=None,
                 hung=True,
                ):
        super().__init__()
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.class_count=class_count
        self.emb_size=emb_size
        self.temp=temp
        self.lambda_=lambda_
        self.c_ratio=c_ratio
        self.unbiased=unbiased
        self.targets=F.normalize(targets.to(self.device),dim=1, eps=1e-12)
        self.centroids=F.normalize(torch.randn(class_count,emb_size,device=self.device),dim=1)
        self.register_buffer("mapping",torch.empty(self.class_count,dtype=torch.long,device=self.device))
        self.target_history=[]
        self.k=k
        self.log=log
        self.hung=hung
        self.ce_weights=None
        if(ce_weights!=None):
            self.ce_weights=ce_weights.to(self.device)
        if(not self.hung):
            self.mapping[torch.arange(class_count,device=self.device)]=torch.arange(class_count,device=self.device)
    def forward(self,logits,labels,warmup=False,part="train"):
        """
        targets : C x D
        logits : B*2 x D
        labels : B*2
        """
        v=F.normalize(logits,p=2,dim=1,eps=1e-12)
        if((not warmup) and part=="train" and self.hung):
            # print("lmao")
            with torch.no_grad():
                labels_flat=labels.view(-1)
                present = labels_flat.unique()
                class_centroids=self.find_class_centeroids(v,labels_flat) # C x D
    
                new = class_centroids[present]
                old = self.centroids[present]
                self.centroids[present] = F.normalize((old*self.c_ratio)+((1-self.c_ratio)*new),dim=1, eps=1e-12)
                
                dist=torch.matmul(self.centroids,self.targets.T)
                dist=dist.detach().cpu().numpy()
                class_indices,target_indices=linear_sum_assignment(-dist)
                self.target_history+=[str(target_indices)]
                 ## Get the Best Target Mapping
                self.mapping[torch.as_tensor(class_indices, device=self.device)] = torch.as_tensor(target_indices, device=self.device)
        
        labels=labels.view(-1,1)
        B=labels.shape[0]
        
        eq_mask= torch.eq(labels,labels.T).to(self.device)
        self_mask = torch.eye(B, device=v.device, dtype=torch.bool)  #2B x 2B
        full_mask= eq_mask  & (~self_mask)
        
        sim_mat= torch.matmul(v,v.T)/self.temp # 2B x 2B
        target_sim_mat=torch.matmul(v,self.targets.T)/self.temp # 2B x C
        
        ## Build The Denominator 
        if(warmup):
            den_logits=sim_mat.masked_fill(self_mask , float('-inf'))
            if(self.unbiased):
                den_logits = den_logits.masked_fill(eq_mask , float('-inf'))
                self_term = sim_mat.diag()
                log_denom = torch.logsumexp(den_logits, dim=1) # 2B
                log_denom = torch.logaddexp(log_denom, self_term)
            else:
                log_denom = torch.logsumexp(den_logits, dim=1)
        else:
            target_mask = torch.zeros((B, self.class_count), device=v.device, dtype=torch.bool)
            t_idx = self.mapping[labels.squeeze(1)]
            target_mask[torch.arange(B, device=v.device), t_idx] = True
            
            sim_denom = sim_mat.masked_fill(self_mask , float('-inf'))
            if(self.unbiased):
                sim_denom = sim_denom.masked_fill(eq_mask , float('-inf'))
                targ_denom = target_sim_mat.masked_fill(target_mask, float('-inf'))
                den_logits = torch.cat([sim_denom,targ_denom],dim=1)
                self_term = sim_mat.diag()
                log_denom = torch.logsumexp(den_logits, dim=1) # 2B
                log_denom = torch.logaddexp(log_denom, self_term)
            else:
                den_logits = torch.cat([sim_denom,target_sim_mat],dim=1)
                log_denom = torch.logsumexp(den_logits, dim=1)

        k_pos=self.k
        
        half = B // 2
        row_idx = torch.arange(B, device=self.device)
        paired_col = row_idx.clone()
        paired_col[:half] += half
        paired_col[half:] -= half
        paired_mask = torch.zeros_like(sim_mat, dtype=torch.bool)
        paired_mask[row_idx, paired_col] = True
        
        scores = torch.rand_like(sim_mat) 
        eligible_mask = full_mask & (~paired_mask)  
        scores.masked_fill_(~eligible_mask.bool(), float('-inf'))   
        vals,idx_k = scores.topk(k_pos, dim=1) # 2B x K
        valid = torch.isfinite(vals)
        
        k_mask=torch.zeros_like(sim_mat,dtype=torch.bool).to(self.device) # 2B x 2B
        row_idx = torch.arange(B, device=self.device).unsqueeze(1).expand_as(idx_k)
        
        k_mask[row_idx[valid], idx_k[valid]] = True
        pos_mask_total = paired_mask | k_mask

        k_each=k_mask.sum(1)
        
        k_pos_vecs = sim_mat #2B x 2B

        supcon_loss=((k_pos_vecs - log_denom.unsqueeze(1))*pos_mask_total.float()).sum(1)/(k_each+1)

        if not warmup:
            tgt_logit = (target_sim_mat.gather(1,t_idx.view(-1,1)).squeeze(1))
            target_loss=(tgt_logit - log_denom)/(k_each+1)

            # target_mse_loss = F.mse_loss(self.targets[t_idx],logits)

            total_loss= supcon_loss + (self.lambda_*target_loss) # - target_mse_loss
        else:
            total_loss = supcon_loss
            target_loss = torch.zeros_like(supcon_loss)
        if(self.ce_weights!=None):
            w = torch.gather(self.ce_weights,0,labels.reshape(-1))
            total_loss=total_loss*w
            supcon_loss = supcon_loss * w
            target_loss = target_loss * w
            w_denom = w.sum().clamp_min(1e-12)
        else:
            w_denom=torch.tensor(total_loss.numel(),device=self.device , dtype=total_loss.dtype)
        return -(total_loss.sum()/(w_denom)) , -(supcon_loss.sum()/(w_denom)) , -(target_loss.sum()/(w_denom))
        
    def find_class_centeroids(self,logits,labels):
        sums=torch.zeros((self.class_count,self.emb_size),device=self.device)
        sums=sums.index_add(0,labels,logits)
        centroids=F.normalize(sums,p=2,dim=1,eps=1e-12)
        return centroids


class FocalCrossEntropy(nn.Module):
    def __init__(self, weights, gamma=2.0,device="cuda"):
        super().__init__()
        self.weights=weights.to(device)
        self.gamma=gamma

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        prob = log_probs.exp()

        targets=targets.view(-1,1)
        log_pt = log_probs.gather(1,targets).squeeze(1)
        pt= prob.gather(1,targets).squeeze(1)
        a=self.weights.gather(0,targets.squeeze(1))
        loss= - a* (((1 - pt)**self.gamma) * log_pt)

        return loss.mean()
        
