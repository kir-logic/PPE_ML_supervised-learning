from __future__ import annotations
import argparse
import csv
import json
import platform
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from skimage.feature import hog

CLASSES = ('hardhat', 'goggles', 'safety_vest')
NAMES_RU = ('Каска', 'Очки', 'Жилет')
EXPERIMENTS = (
    ('E1_10_real',10,False),
    ('E2_10_aug',10,True),
    ('E3_30_real',30,False),
)


def get_files(root, split, label):
    d=Path(root)/split/label
    return sorted(p for p in d.glob('*.jpg'))


def augment(im, seed):
    """Label-preserving augmentation; no hue change because PPE colors can be meaningful."""
    r=random.Random(seed)
    im=im.convert('RGB')
    if r.random() < .5:
        im=ImageOps.mirror(im)
    im=im.rotate(r.uniform(-12,12),resample=Image.Resampling.BICUBIC,fillcolor=(128,128,128))
    im=ImageEnhance.Brightness(im).enhance(r.uniform(.75,1.25))
    im=ImageEnhance.Contrast(im).enhance(r.uniform(.85,1.15))
    if r.random() < .40:
        im=im.filter(ImageFilter.GaussianBlur(radius=r.uniform(.15,.8)))
    return im


class Encoder:
    def __init__(self, name):
        self.name=name
        if name == 'mobilenet':
            import torch
            from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
            self.torch=torch
            try:
                model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
            except Exception as exc:
                raise RuntimeError('Не удалось загрузить предобученные веса MobileNetV3. '
                    'Подключите интернет для первого запуска или используйте --encoder hog. '\
                    f'Детали: {exc}') from exc
            model.classifier=torch.nn.Identity()
            self.model=model.eval().to('cpu')
            from torchvision import transforms
            self.transform=transforms.Compose([
                transforms.Resize((224,224)),transforms.ToTensor(),
                transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
        elif name != 'hog':
            raise ValueError('Неизвестный encoder')

    def encode(self, images):
        if self.name == 'hog':
            features=[]
            for im in images:
                gray=np.asarray(im.convert('L').resize((96,96)),dtype=np.float32)/255.0
                features.append(hog(gray,orientations=9,pixels_per_cell=(8,8),
                     cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True))
            return np.asarray(features,dtype=np.float32)
        result=[]
        torch=self.torch
        with torch.inference_mode():
            for start in range(0,len(images),32):
                batch=torch.stack([self.transform(im) for im in images[start:start+32]])
                output=self.model(batch).cpu().numpy()
                result.append(output)
        return np.concatenate(result,axis=0)


def encode_paths(encoder, paths, cache):
    missing=[p for p in paths if str(p) not in cache]
    for start in range(0,len(missing),48):
        todo=missing[start:start+48]
        ims=[]
        for p in todo:
            with Image.open(p) as im:
                ims.append(im.convert('RGB'))
        vecs=encoder.encode(ims)
        for p,v in zip(todo,vecs):
            cache[str(p)]=v
    return np.vstack([cache[str(p)] for p in paths])


def chart_bars(rows,out,metric,title):
    labels=[name.replace('_',' ') for name,_,_ in EXPERIMENTS]
    means=[]; stds=[]
    for name,_,_ in EXPERIMENTS:
        values=[r[metric] for r in rows if r['experiment']==name]
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values,ddof=1)) if len(values)>1 else 0)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(labels,means,yerr=stds,capsize=4)
    ax.set_ylim(0,1.05)
    ax.set_ylabel(metric)
    ax.set_title(title)
    for i,v in enumerate(means):
        ax.text(i,min(1.02,v+.025),f'{v:.3f}',ha='center',va='bottom',fontsize=9)
    fig.tight_layout()
    fig.savefig(out,dpi=170)
    plt.close(fig)


def cm_plot(y_true,y_pred,out):
    cm=confusion_matrix(y_true,y_pred,labels=list(range(len(CLASSES))))
    fig,ax=plt.subplots(figsize=(6,5.5))
    im=ax.imshow(cm,cmap='Blues')
    ax.set_xticks(range(3),NAMES_RU)
    ax.set_yticks(range(3),NAMES_RU)
    ax.set_xlabel('Предсказанный класс')
    ax.set_ylabel('Истинный класс')
    ax.set_title('Матрица ошибок (повтор 1)')
    for i in range(3):
        for j in range(3):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
    fig.colorbar(im,ax=ax,fraction=.045)
    fig.tight_layout()
    fig.savefig(out,dpi=170)
    plt.close(fig)


def run(data,out,encoder_name='mobilenet',seeds=(42,123,2026),augment_count=5):
    data=Path(data);out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    paths={(sp,cl):get_files(data,sp,cl) for sp in ('train','val','test') for cl in CLASSES}
    for cl in CLASSES:
        for split,n in (('train',30),('val',10),('test',20)):
            if len(paths[split,cl]) != n:
                raise ValueError(f'{split}/{cl}: ожидается {n} фото, найдено {len(paths[split,cl])}. Запустите prepare_dataset.py')
    print('Инициализация:',encoder_name)
    encoder=Encoder(encoder_name)
    cache={}
    val_paths=[p for cl in CLASSES for p in paths['val',cl]]
    test_paths=[p for cl in CLASSES for p in paths['test',cl]]
    y_val=np.array([i for i,cl in enumerate(CLASSES) for _ in paths['val',cl]])
    y_test=np.array([i for i,cl in enumerate(CLASSES) for _ in paths['test',cl]])
    X_val=encode_paths(encoder,val_paths,cache)
    X_test=encode_paths(encoder,test_paths,cache)
    # Real examples: same features used across all experiments and repeats.
    train_paths=[p for cl in CLASSES for p in paths['train',cl]]
    encode_paths(encoder,train_paths,cache)
    rows=[]
    for experiment,nreal,use_aug in EXPERIMENTS:
        for i_seed,seed in enumerate(seeds):
            rng=random.Random(seed)
            chosen={cl:rng.sample(paths['train',cl],nreal) for cl in CLASSES}
            sample_paths=[p for cl in CLASSES for p in chosen[cl]]
            y_train=[j for j,cl in enumerate(CLASSES) for _ in chosen[cl]]
            X_real=encode_paths(encoder,sample_paths,cache)
            if use_aug:
                aug_images=[]
                for cl in CLASSES:
                    for p in chosen[cl]:
                        with Image.open(p) as im:
                            base=im.convert('RGB')
                            for k in range(augment_count):
                                # Different deterministic augmentations for each seed and image.
                                salt=int.from_bytes(p.name.encode('utf-8')[:4].ljust(4,b'0'),'big')
                                aug_images.append(augment(base,seed*100003 + salt + k*97))
                X_aug=encoder.encode(aug_images)
                X_train=np.vstack([X_real,X_aug])
                y_aug=[j for j,cl in enumerate(CLASSES) for _ in chosen[cl] for k in range(augment_count)]
                y_train=np.array(y_train+y_aug)
            else:
                X_train=X_real
                y_train=np.asarray(y_train)
            clf=LogisticRegression(max_iter=3000,C=1.0,random_state=seed,solver='lbfgs')
            clf.fit(X_train,y_train)
            for split,X,y in (('validation',X_val,y_val),('test',X_test,y_test)):
                pred=clf.predict(X)
                prec,rec,f1,_=precision_recall_fscore_support(y,pred,average='macro',zero_division=0)
                row={'experiment':experiment,'repeat':i_seed+1,'seed':seed,'split':split,
                     'n_real_per_class':nreal,'augmented':bool(use_aug),
                     'n_aug_per_real':augment_count if use_aug else 0,
                     'n_train_total':int(len(y_train)),
                     'accuracy':float(accuracy_score(y,pred)),
                     'precision_macro':float(prec),'recall_macro':float(rec),'f1_macro':float(f1)}
                rows.append(row)
                if i_seed == 0 and split == 'test':
                    cm_plot(y,pred,out/f'confusion_{experiment}.png')
                    pred_rows=[{'file':str(p.relative_to(data)), 'true':CLASSES[int(t)],
                                'predicted':CLASSES[int(pp)]} for p,t,pp in zip(test_paths,y,pred)]
                    with (out/f'predictions_{experiment}.csv').open('w',newline='',encoding='utf-8-sig') as f:
                        w=csv.DictWriter(f,fieldnames=list(pred_rows[0]));w.writeheader();w.writerows(pred_rows)
            print(experiment,'repeat',i_seed+1,'test F1:',f'{rows[-1]["f1_macro"]:.3f}')
            if i_seed==0:
                joblib.dump({'classifier':clf,'encoder_name':encoder_name,'classes':CLASSES},out/f'model_{experiment}.joblib')
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for exp,_,_ in EXPERIMENTS:
        for split in ('validation','test'):
            subset=[r for r in rows if r['experiment']==exp and r['split']==split]
            record={'experiment':exp,'split':split,'n_repeats':len(subset)}
            for field in ('accuracy','precision_macro','recall_macro','f1_macro'):
                values=[r[field] for r in subset]
                record[field+'_mean']=float(np.mean(values))
                record[field+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else 0
            summary.append(record)
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    test_rows=[r for r in rows if r['split']=='test']
    chart_bars(test_rows,out/'accuracy_comparison.png','accuracy','Accuracy на тестовой выборке')
    chart_bars(test_rows,out/'f1_comparison.png','f1_macro','Macro F1 на тестовой выборке')
    try:
        import torch,torchvision
        torch_version=torch.__version__;vision_version=torchvision.__version__
    except Exception:
        torch_version=vision_version='not imported'
    import sklearn
    metadata={'status':'finished_on_real_data','encoder':encoder_name,'classifier':'LogisticRegression(C=1, max_iter=3000)',
        'seeds':list(seeds),'augment_count':augment_count,'num_classes':3,
        'versions':{'python':platform.python_version(),'numpy':np.__version__,
             'sklearn':sklearn.__version__,'torch':torch_version,'torchvision':vision_version},
        'warning':'Проверить источник данных и ручным просмотром исключить визуально похожие сцены между разбиениями. '
                  'Это классификация вырезанных объектов, а не детекция нарушений на полных кадрах.'}
    (out/'experiment_info.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Результаты сохранены в',out)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/processed')
    p.add_argument('--out',default='results')
    p.add_argument('--encoder',choices=['mobilenet','hog'],default='mobilenet')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    p.add_argument('--augment-count',type=int,default=5)
    a=p.parse_args()
    run(a.data,a.out,a.encoder,tuple(a.seeds),a.augment_count)
