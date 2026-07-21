import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import random

# class SwooshL(nn.Module):
#     def __init__(self,):
#         super(SwooshL,self).__init__()

#     def forward(self,x):
#         out=torch.log(1+torch.exp(x-4))-0.08*x-0.035
#         return out

# class SwooshR(nn.Module):
#     def __init__(self,):
#         super(SwooshR,self).__init__()
    
#     def forward(self,x):
#         out=torch.log(1+torch.exp(x-1))-0.08*x-0.313261687
#         return out

class SwooshL(nn.Module):
    def forward(self, x):
        return F.softplus(x - 4.0) - 0.08 * x - 0.035

class SwooshR(nn.Module):
    def forward(self, x):
        return F.softplus(x - 1.0) - 0.08 * x - 0.313261687


class BiasNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6, min_rms: float = 0.05):
        super(BiasNorm, self).__init__()
        self.bias = nn.Parameter(torch.zeros(channels))
        self.scalar = nn.Parameter(torch.ones(channels))
        self.eps = eps
        self.min_rms = min_rms

    def forward(self, x):
        mean_square = torch.mean((x - self.bias) ** 2, dim=-1, keepdim=True)
        rms = torch.sqrt(mean_square.clamp_min(self.min_rms * self.min_rms))
        out = x * self.scalar / rms
        return out

class RMSNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * (self.scale / rms)

class ConvEmbed(nn.Module):
    def __init__(self,feature_dim,in_channel,hidden_size):
        super(ConvEmbed,self).__init__()
        self.conv_layer=nn.Sequential(
            nn.Conv2d(in_channel,8,3,(1,2),(0,1)),
            nn.Conv2d(8,32,3,(2,2),0),
            nn.Conv2d(32,128,3,(1,2),0),

        )

        self.se_layer=nn.Sequential(
            nn.Conv2d(128,128,(7,7),1,3,groups=128,bias=False),
            nn.Conv2d(128,384,1,1,0,bias=False),
            SwooshL(),
            nn.Conv2d(384,128,1,1,0,bias=False),
        )

        self.proj=nn.Sequential(
            nn.Linear((feature_dim-5)//8*128,hidden_size,bias=False),
            BiasNorm(hidden_size),
        )


    def forward(self,x):
        x=self.conv_layer(x)
        x=x+self.se_layer(x) #shape[b,c,seq,w]
        x=x.permute(0,2,3,1).contiguous()  #shape[b,seq,w,c]
        x=x.view(*x.shape[:2],-1)
        x=self.proj(x)
        return x


class MHSA(nn.Module):
    def __init__(self,in_channel:int,head_num:int,head_dim:int,max_pos_len:int):
        super(MHSA,self).__init__()
        self.proj_q=nn.Linear(in_channel,head_num*head_dim)
        self.proj_k=nn.Linear(in_channel,head_num*head_dim)

        self.pos_embed=nn.Embedding(2*max_pos_len+1,head_dim)
        self.head_num=head_num
        self.head_dim=head_dim
        self.max_pos_len=max_pos_len
        self.scale=head_dim**-0.5
    
    def forward(self,query:torch.Tensor,key,padding_mask,attention_mask):
        query=self.proj_q(query)    #shape[b,n,dim]
        b,n,_=query.shape
        query=query.view(b,n,self.head_num,self.head_dim)
        query=query.permute(0,2,1,3).contiguous()   #shape[b,head_num,n,head_dim]

        key=self.proj_k(key)    #shape[b,m,dim]
        b,m,_=key.shape
        key=key.view(b,m,self.head_num,self.head_dim)
        key=key.permute(0,2,1,3).contiguous()   #shape[b,head_num,m,head_dim]

        score=torch.einsum("bhnd,bhmd->bhnm",(query,key))* self.scale   #shape[b,head_num,n,m]

        #skaw position embedding(内存优化版本)
        rel_score=torch.einsum("bhnd,md->bhnm",(query,self.pos_embed.weight))  #shape[b,head_num,n,2*max_pos_len+1]

        i=torch.arange(n,device=query.device)[:,None]
        j=torch.arange(m,device=query.device)[None,:]
        rel_pos=(i-j).clamp(-self.max_pos_len,self.max_pos_len)+self.max_pos_len #shape[n,m]
        indx=rel_pos.unsqueeze(0).unsqueeze(0).expand(b,self.head_num,-1,-1)  #shape[b,head_num,n,m]
        score=score+torch.gather(rel_score,3,indx)*self.scale  #shape[b,head_num,n,m]

        key_padding_mask = padding_mask
        if key_padding_mask is not None:
            assert key_padding_mask.ndim == 2
            assert key_padding_mask.shape[0] == b
            assert key_padding_mask.shape[1] == m, (key_padding_mask.shape, score.shape)
            score = score.masked_fill(
                key_padding_mask.view(b, 1, 1, m),
                torch.finfo(score.dtype).min,
            )
        
        if attention_mask is not None:
            if attention_mask.ndim==2:
                attention_mask=attention_mask.view(1,1,*attention_mask.shape)
            elif attention_mask.ndim==3:
                attention_mask=attention_mask.view(attention_mask.shape[0],1,*attention_mask.shape[1:])
            score=score.masked_fill(attention_mask,torch.finfo(score.dtype).min)

        all_masked = (score == torch.finfo(score.dtype).min).all(dim=-1)
        if all_masked.any():
            raise RuntimeError("MHSA all masked")
        
        out=torch.softmax(score,dim=-1)  #shape[b,head_num,n,m]

        # key mask 只能阻止有效 query attend 到 padding key；
        # 这里额外清掉 padding query，避免 padding 位置产生非零输出。
        if key_padding_mask is not None and key_padding_mask.shape[1] == n:
            out = out.masked_fill(key_padding_mask.view(b, 1, n, 1), 0.0)

        return out


class NLA(nn.Module):
    def __init__(self,in_channel:int,inner_channel:int,head_num:int):
        super(NLA,self).__init__()
        self.linear=nn.Linear(in_channel,3*inner_channel)
        self.proj=nn.Linear(inner_channel,in_channel)
        self.head_num=head_num

    def forward(self,x:torch.Tensor,attn_weight:torch.Tensor):
        x=self.linear(x) #shape[b,n,3*dim]
        x1,x2,x3=torch.chunk(x,3,-1) #shape[b,n,dim]
        b,n,_=x1.shape
        value=torch.tanh(x1)*x2
        value=value.view(b,n,self.head_num,-1).permute(0,2,1,3).contiguous()  #shape[b,h,n,d]
        out=torch.einsum("bhnm,bhmd->bhnd",(attn_weight,value))  #shape[b,h,m,d]
        out=out.permute(0,2,1,3).contiguous().view(b,n,-1)  #shape[b,m,dim]
        out= self.proj(x3*out)
        return out

class SA(nn.Module):
    def __init__(self,in_channel:int,head_num:int,head_dim:int):
        super(SA,self).__init__()
        self.linear=nn.Linear(in_channel,head_dim*head_num)
        self.proj=nn.Linear(head_dim*head_num,in_channel)
        self.head_num=head_num

    def forward(self,x:torch.Tensor,attn_weight:torch.Tensor):
        value=self.linear(x)  #shape[b,n,dim]
        b,n,_=value.shape
        value=value.view(b,n,self.head_num,-1).permute(0,2,1,3).contiguous()  #shape[b,h,n,d]
        out=torch.einsum("bhnm,bhmd->bhnd",(attn_weight,value))  #shape[b,h,m,d]
        out=out.permute(0,2,1,3).contiguous().view(b,n,-1)  #shape[b,m,dim]
        out=self.proj(out)
        return out


class FFN(nn.Module):
    def __init__(self,in_channel:int,hidden_dim:int,drupout_rate:float=0.1):
        super(FFN,self).__init__()
        self.norm = RMSNorm(in_channel)
        self.linear1=nn.Linear(in_channel,hidden_dim)
        self.act1=SwooshL()
        self.dropout1=nn.Dropout(drupout_rate)
        self.linear2=nn.Linear(hidden_dim,in_channel)
        self.dropout2=nn.Dropout(drupout_rate)
    
    def forward(self,x):
        x = self.norm(x)
        x=self.dropout1(self.act1(self.linear1(x)))
        out=self.dropout2(self.linear2(x))
        return out


class ConvBlock(nn.Module):
    def __init__(self,in_channel:int,kernel_size:int=31,chunk_size:list=[16,32,64,-1],dropout_rate:float=0.1, branch_scale:float=0.5):
        super(ConvBlock,self).__init__()
        
        self.in_channel=in_channel
        self.kernel_size=kernel_size
        self.chunk_size=chunk_size
        self.left_pad=kernel_size//2
        self.branch_scale=branch_scale

        self.in_proj=nn.Linear(in_channel,2*in_channel)
        self.glu=nn.GLU(dim=-1)
        self.causal_conv=nn.Conv1d(in_channel,in_channel,self.left_pad+1,1,0,groups=in_channel)
        self.chunkwise_conv=nn.Conv1d(in_channel,in_channel,kernel_size,1,self.left_pad,groups=in_channel)
        self.act=SwooshR()
        self.dropout=nn.Dropout(dropout_rate)
        self.out_proj=nn.Linear(in_channel,in_channel)
    
    def get_chunk_size(self):
        if isinstance(self.chunk_size, int):
            return self.chunk_size

        if self.training:
            return random.choice(self.chunk_size)

        for s in self.chunk_size:
            if s != -1:
                return s

        return -1
        
    def forward(self,x,padding_mask=None):
        # x: [B, T, C]
        if padding_mask is not None:
            assert padding_mask.ndim == 2
            assert padding_mask.shape[0] == x.shape[0]
            assert padding_mask.shape[1] == x.shape[1], (padding_mask.shape, x.shape)
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        b,t,c=x.shape
        chunk_size=self.get_chunk_size()

        x=self.in_proj(x)
        x=self.glu(x)

        # Linear/GLU 有 bias，即使输入 padding 是 0，输出也可能非 0；
        # 进入时域卷积前必须再次清掉 padding，避免 padding 污染有效帧。
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        x=x.transpose(1,2)  #shape[b,dim,seq]
        if chunk_size==-1:
            chunk_size=t

        pad_t=(chunk_size-t%chunk_size)%chunk_size
        if pad_t>0:
            x_work=F.pad(x,(0,pad_t))
            if padding_mask is not None:
                pad_mask=torch.ones(b,pad_t,device=padding_mask.device,dtype=torch.bool)
                mask_work=torch.cat([padding_mask.bool(),pad_mask],dim=1)
            else:
                mask_work=None
        else:
            x_work=x
            mask_work=padding_mask.bool() if padding_mask is not None else None

        if mask_work is not None:
            x_work=x_work.masked_fill(mask_work.unsqueeze(1),0.0)

        _,_,t_pad=x_work.shape
        num_chunks=t_pad//chunk_size

        x_causal_in=F.pad(x_work,(self.left_pad,0))
        x_causal=self.causal_conv(x_causal_in)

        x_chunk=x_work.view(b,c,num_chunks,chunk_size)
        x_chunk=x_chunk.permute(0,2,1,3).contiguous()
        x_chunk=x_chunk.view(b*num_chunks,c,chunk_size)

        x_chunk=self.chunkwise_conv(x_chunk)
        x_chunk = x_chunk.view(b, num_chunks, c, chunk_size)
        x_chunk = x_chunk.permute(0, 2, 1, 3).contiguous()
        x_chunk = x_chunk.view(b, c, t_pad)

        x=self.branch_scale*(x_causal+x_chunk)

        if mask_work is not None:
            x=x.masked_fill(mask_work.unsqueeze(1),0.0)

        x=x[:,:,:t]
        x=x.transpose(1,2)  #shape[b,seq,dim]
        x=self.dropout(self.act(x))

        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        out=self.out_proj(x)

        if padding_mask is not None:
            out=out.masked_fill(padding_mask.unsqueeze(-1),0.0)

        return out



class Bypass(nn.Module):
    def __init__(self,factor:float=0.2,steps:int=2000):
        super(Bypass,self).__init__()
        self.current_factor=np.random.random()*0.1+0.9
        self.gamma=(self.current_factor-factor)/steps
        self.factor=factor


    def update(self,):
        self.current_factor= np.clip(self.current_factor-self.gamma,self.factor,1.0)
    
    def forward(self,x,y):
        length=x.shape[1]
        # if self.training:
        #     out=(1-self.current_factor)*x+self.current_factor*y[:,:length,:]
        #     self.update()
        # else:
        out=(1-self.factor)*x+self.factor*y[:,:length,:]
        return out


class downsample(nn.Module):
    def __init__(self,sample_num:int):
        super(downsample,self).__init__()
        self.weight=nn.Parameter(torch.zeros(sample_num))
        self.sample_num=sample_num

    def forward(self,x,padding_mask,attn_mask,*args,**kwargs):
        b,t,c=x.shape
        if padding_mask is not None:
            assert padding_mask.shape[0] == b
            assert padding_mask.shape[1] == t, (padding_mask.shape, x.shape)
        s=self.sample_num

        out_t=(t+s-1)//s
        target_t=out_t*s
        pad_t=target_t-t

        if(pad_t>0):
            pad_x=torch.zeros(b,pad_t,c,device=x.device,dtype=x.dtype)
            x=torch.cat([x,pad_x],dim=1)
            if padding_mask is not None:
                pad_mask=torch.ones(b,pad_t,device=padding_mask.device,dtype=padding_mask.dtype).bool()
                padding_mask=torch.cat([padding_mask,pad_mask],dim=1)
        
        if padding_mask is not None:
            valid=~padding_mask
            idx = torch.arange(target_t, device=x.device).view(1, target_t)
            idx = idx.expand(b, target_t)
            last_valid_idx = torch.where(valid,idx,torch.zeros_like(idx),).cummax(dim=1).values
            x = x.gather(dim=1,index=last_valid_idx.unsqueeze(-1).expand(b, target_t, c),)
        
        x=x.view(b,out_t,s,c)
        w=torch.softmax(self.weight,dim=0)
        out=torch.einsum("btsc,s->btc",(x,w))

        if padding_mask is not None:
            # 一个 downsample group 中只要存在有效帧，该输出就应为有效；
            # 只有整组全是 padding，才把输出标为 padding。
            valid_group=(~padding_mask).view(b,out_t,s).any(dim=2)
            padding_mask=~valid_group
            out = out.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        if attn_mask is not None:
            if attn_mask.ndim==2:
                attn_mask=attn_mask[::s,::s]
            elif attn_mask.ndim==3:
                attn_mask=attn_mask[:,::s,::s]

        return out,padding_mask,attn_mask


class upsample(nn.Module):
    def __init__(self,sample_num:int):
        super(upsample,self).__init__()
        self.sample_num=sample_num
    
    def forward(self,x,*args,**kwargs):
        b,t,c=x.shape
        y=x.unsqueeze(2).expand(b,t,self.sample_num,c).contiguous()
        out=y.view(b,t*self.sample_num,c)
        return out


class moudleGroup(nn.Module):
    def __init__(self,in_channel:int,head_num:int,head_dim:int,kernel_size:int,ffn_hidden:int,factor:float=1.0):
        super(moudleGroup,self).__init__()
        self.sa=SA(in_channel,head_num,head_dim)
        self.conv=ConvBlock(in_channel,kernel_size)
        self.ffn=FFN(in_channel,ffn_hidden)
        self.factor=factor
    
    def forward(self,x:torch.Tensor,attn_weight:torch.Tensor,padding_mask=None):
        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        x=x+self.factor*self.sa(x,attn_weight)
        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        x=x+self.factor*self.conv(x,padding_mask=padding_mask)
        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        out=x+self.factor*self.ffn(x)
        if padding_mask is not None:
            out=out.masked_fill(padding_mask.unsqueeze(-1),0.0)

        return out


class zipformer_Block(nn.Module):
    def __init__(self,in_channel:int,ffn_hidden:int,head_num:int,head_dim:int,kernel_size:int,max_pos_len:int,factor:float=0.5):
        super(zipformer_Block,self).__init__()
        self.ffn=FFN(in_channel,int(ffn_hidden*0.75)) #3/4 hidden dimension
        self.mhsa=MHSA(in_channel,head_num,head_dim,max_pos_len)
        self.nla=NLA(in_channel,int(0.75*in_channel),head_num)  #3/4 input dimemsion
        self.group1=moudleGroup(in_channel,head_num,head_dim,kernel_size,ffn_hidden,factor)
        self.bypass1=Bypass()
        self.group2=moudleGroup(in_channel,head_num,head_dim,kernel_size, int(1.25*ffn_hidden),factor) #5/4 hidden dimension
        self.biasnorm=BiasNorm(in_channel)
        self.bypass2=Bypass()
        self.factor=factor
    
    def forward(self,x:torch.Tensor,padding_mask:torch.Tensor,attention_mask:torch.Tensor):
        # block 边界先清零 padding；后续子模块也会继续清零，
        # 避免 Linear/Conv bias 把 padding 帧重新激活。
        if padding_mask is not None:
            assert padding_mask.shape[0] == x.shape[0]
            assert padding_mask.shape[1] == x.shape[1], (padding_mask.shape, x.shape)
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        attn_weight=self.mhsa(x,x,padding_mask,attention_mask)

        ffn_branch=self.factor*self.ffn(x)
        if padding_mask is not None:
            ffn_branch=ffn_branch.masked_fill(padding_mask.unsqueeze(-1),0.0)
        ffn_out=ffn_branch+x
        if padding_mask is not None:
            ffn_out=ffn_out.masked_fill(padding_mask.unsqueeze(-1),0.0)

        nla_branch=self.factor*self.nla(ffn_out,attn_weight)
        if padding_mask is not None:
            nla_branch=nla_branch.masked_fill(padding_mask.unsqueeze(-1),0.0)
        nla_out=nla_branch+ffn_out
        if padding_mask is not None:
            nla_out=nla_out.masked_fill(padding_mask.unsqueeze(-1),0.0)

        group1_out=self.group1(nla_out,attn_weight,padding_mask=padding_mask)
        out1=self.bypass1(x,group1_out)
        if padding_mask is not None:
            out1=out1.masked_fill(padding_mask.unsqueeze(-1),0.0)

        group2_out=self.group2(out1,attn_weight,padding_mask=padding_mask)
        group2_norm=self.biasnorm(group2_out)
        if padding_mask is not None:
            group2_norm=group2_norm.masked_fill(padding_mask.unsqueeze(-1),0.0)
        out2=self.bypass2(x,group2_norm)
        if padding_mask is not None:
            out2 = out2.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return out2

class stage(nn.Module):
    def __init__(self,blocks:list,downsample:downsample|None,upsample:upsample|None):
        super(stage,self).__init__()
        self.blocks=nn.ModuleList(blocks)
        if downsample is not None:
            self.downsample=downsample
        if upsample is not None:
            self.upsample=upsample
    
    def forward(self,x,padding_mask,attention_mask,*args,**kwargs):
        orig_padding_mask=padding_mask
        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)

        if hasattr(self,"downsample"):
            x,padding_mask,attention_mask=self.downsample(x,padding_mask,attention_mask,*args,**kwargs)
        for block in self.blocks:
            x=block(x,padding_mask,attention_mask)
        if hasattr(self,"upsample"):
            x=self.upsample(x,*args,**kwargs)
            # upsample 可能因为 ceil 分组略长，返回给外层 bypass 前按照原始 mask 清零。
            if orig_padding_mask is not None:
                x=x[:,:orig_padding_mask.shape[1],:]
                x=x.masked_fill(orig_padding_mask.unsqueeze(-1),0.0)
        return x

def tensor_stat(name, x, threshold=100.0):
    if not isinstance(x, torch.Tensor):
        print(name, "is not tensor:", type(x))
        return

    with torch.no_grad():
        finite = torch.isfinite(x).all().item()
        abs_max = x.detach().abs().max().item()
        mean = x.detach().mean().item()
        std = x.detach().std().item()

        if (not finite) or abs_max > threshold:
            print(
                name,
                "shape=", tuple(x.shape),
                "finite=", finite,
                "abs_max=", abs_max,
                "mean=", mean,
                "std=", std,
            )

class zipformer(nn.Module):
    def __init__(self,layerlist:list,embedlist:list,feedlist:list,headlist:list,kernellist:list,samplelist:list,feature_dim:int,max_pos_len:int=250):
        super(zipformer,self).__init__()
        self.embedlist=embedlist
        self.num_stages=len(embedlist)
        self.max_embed_dim=max(embedlist)

        self.conv_embed=ConvEmbed(feature_dim,1,embedlist[0])
        for i,(nlayer,embed_dim,ffn_hidden,head_num,kernel_size,nsample) in enumerate(zip(layerlist,embedlist,feedlist,headlist,kernellist,samplelist)):
            container=list()
            downsample_layer=None
            upsample_layer=None
            if i!=0:
                downsample_layer=downsample(nsample)
            for _ in range(nlayer):
                block=zipformer_Block(embed_dim,ffn_hidden,head_num,embed_dim//head_num,kernel_size,max_pos_len)
                container.append(block)
            if i!=0:
                upsample_layer=upsample(nsample)
                setattr(self,f"bypass{i}",Bypass())
            setattr(self,f"stage{i}",stage(container,downsample_layer,upsample_layer))
        self.downsample=downsample(2)

    def convert_num_channels(self,x,target_dim):
        cur_dim=x.shape[-1]
        if cur_dim==target_dim:
            return x
        if cur_dim>target_dim:
            return x[...,:target_dim]   
        
        pad_dim=target_dim-cur_dim
        pad = torch.zeros(*x.shape[:-1],pad_dim,dtype=x.dtype,device=x.device,)
        
        return torch.cat([x, pad], dim=-1)

    def get_full_dim_output(self,outputs):
        ans = outputs[-1]
        cur_dim = ans.size(-1)

        if cur_dim == self.max_embed_dim:
            return ans

        pieces = [ans]

        for x in reversed(outputs[:-1]):
            dim = x.size(-1)

            if dim > cur_dim:
                pieces.append(x[..., cur_dim:dim])
                cur_dim = dim

            if cur_dim == self.max_embed_dim:
                break

        return torch.cat(pieces, dim=-1)


    def forward(self,x,padding_mask,attention_mask=None,feat_lens=None,**kwargs):
        x=self.conv_embed(x)
        if padding_mask is not None:
            assert padding_mask.shape[0] == x.shape[0]
            assert padding_mask.shape[1] == x.shape[1], (padding_mask.shape, x.shape)
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)
        # tensor_stat("conv_embed_out", x)
        outputs = []
        for i in range(self.num_stages):
            stage=getattr(self,f"stage{i}")
            target_dim=self.embedlist[i]
            x=self.convert_num_channels(x,target_dim)
            if padding_mask is not None:
                x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)
            # tensor_stat(f"stage{i}_input_after_convert", x)
            if i==0:
                x=stage(x,padding_mask,attention_mask)
                if padding_mask is not None:
                    x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)
                # tensor_stat("stage0_out", x)
            else:
                bypass=getattr(self,f"bypass{i}")
                y=stage(x,padding_mask,attention_mask)
                # tensor_stat(f"stage{i}_raw_out", y)
                x=bypass(x,y)
                if padding_mask is not None:
                    x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)
                # tensor_stat(f"stage{i}_bypass_out", x)
            outputs.append(x)
        x=self.get_full_dim_output(outputs)
        if padding_mask is not None:
            x=x.masked_fill(padding_mask.unsqueeze(-1),0.0)
        # tensor_stat("full_dim_output", x)
        out=self.downsample(x,padding_mask,attention_mask)
        # tensor_stat("final_downsample_out", out[0])
        return out


class decoder(nn.Module):
    def __init__(self,vocab_size:int,embedding_dim:int,context_size:int):
        super(decoder,self).__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim)
        self.conv=nn.Conv1d(embedding_dim,embedding_dim,context_size,groups=embedding_dim)
        self.out_proj=nn.Linear(embedding_dim,embedding_dim)
        self.context_size=context_size
    
    def forward(self,x:torch.Tensor):
        # x=F.pad(x,(self.context_size-1,0),value=-1)
        mask=(x>=0).unsqueeze(-1).to(dtype=torch.float32,device=x.device)  #shape[b,seq,1]
        x=torch.clamp(x,min=0)
        x=self.embedding(x)  #shape[b,seq,dim]
        x=(x*mask).transpose(1,2)  #shape[b,dim,seq]
        x=torch.relu(self.conv(x))
        x=x.transpose(1,2)  #shape[b,seq-1,dim]
        out=self.out_proj(x)
        return out

    # @torch.no_grad()
    # def inference(self,x:torch.Tensor):
    #     assert(x.shape[-1]==self.context_size)
    #     mask=(x>=0).unsqueeze(-1).to(dtype=torch.float32,device=x.device) 
    #     x=torch.clamp(x,min=0)
    #     x=self.embedding(x)
    #     x=(x*mask).transpose(1,2)
    #     x=torch.relu(self.conv(x))
    #     x=x.transpose(1,2)
    #     out=self.out_proj(x)
    #     return out


class joiner(nn.Module):
    def __init__(self,dim:int,vocab_size:int):
        super(joiner,self).__init__()
        self.output_linear=nn.Linear(dim,vocab_size)
        with torch.no_grad():
            self.output_linear.bias.zero_()
            self.output_linear.bias[0] = 4.0
    
    def forward(self,encoder_out:torch.Tensor,decoder_out:torch.Tensor):
        encoder_out=encoder_out.unsqueeze(2) #shape[b,t,1,d]
        decoder_out=decoder_out.unsqueeze(1) #shape[b,1,u+1,d]
        x=torch.tanh(encoder_out+decoder_out)
        logits=self.output_linear(x)
        return logits

