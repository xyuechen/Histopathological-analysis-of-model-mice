import time
import os
import argparse
from functools import partial
import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
import h5py
import openslide
from tqdm import tqdm
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from dinov2.hub.backbones import dinov2_vitl14_reg


device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')


data_h5_dir = './result/svs'
data_slide_dir = './data/svs'
csv_path = './result/svs/process_list_autogen.csv'
feat_dir = './result/svs/FEATURES'

model_name = 'dinov2_vitl14_reg' 


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
OPENAI_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_STD = [0.26862954, 0.26130258, 0.27577711]

MODEL2CONSTANTS = {
	"resnet50_trunc": {
		"mean": IMAGENET_MEAN,
		"std": IMAGENET_STD
	},
	"uni_v1":
	{
		"mean": IMAGENET_MEAN,
		"std": IMAGENET_STD
	},
    "dinov2_vitl14_reg":{
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD
    }
}

def get_eval_transforms(mean, std, target_img_size = -1):
	trsforms = []
	if target_img_size > 0:
		trsforms.append(transforms.Resize(target_img_size))
	trsforms.append(transforms.ToTensor())
	trsforms.append(transforms.Normalize(mean, std))
	trsforms = transforms.Compose(trsforms)
	return trsforms

def get_encoder(model_name, target_img_size=224):
    print('loading model checkpoint')

    if model_name == 'uni_v1':
        HAS_UNI = True
        UNI_CKPT_PATH = '/checkpoint.bin'
        assert HAS_UNI, 'UNI is not available'
        model = timm.create_model("vit_large_patch16_224",
                            init_values=1e-5, 
                            num_classes=0, 
                            dynamic_img_size=True)
        model.load_state_dict(torch.load(UNI_CKPT_PATH, map_location="cpu"), strict=True)
    

    elif model_name == "dinov2_vitl14_reg":
        
        dinov2_ckpt_path = r'/dinov2_vitl14_reg4_pretrain.pth'
        assert os.path.exists(dinov2_ckpt_path), f"DINOv2 loss: {dinov2_ckpt_path}"

        model = dinov2_vitl14_reg(pretrained=False)
        state_dict = torch.load(dinov2_ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)

      
        def forward_wrapper(x):
            feat_dict = model.forward_features(x)
            cls_token = feat_dict["x_norm_clstoken"]  # (B,1024)
            return cls_token
        model.forward = forward_wrapper

    

    elif model_name == "resnet50_trunc":
        raise NotImplementedError("TimmCNNEncoder resnet50_trunc")

    else:
        raise NotImplementedError(f"model {model_name} not supported")
    
   
    constants = MODEL2CONSTANTS[model_name]
    img_transforms = get_eval_transforms(mean=constants['mean'],
                                         std=constants['std'],
                                         target_img_size = target_img_size)
    return model, img_transforms


class Whole_Slide_Bag_FP(Dataset):
	def __init__(self,
		file_path,
		wsi,
		img_transforms=None):
		self.wsi = wsi
		self.roi_transforms = img_transforms
		self.file_path = file_path
		with h5py.File(self.file_path, "r") as f:
			dset = f['coords']
			self.patch_level = f['coords'].attrs['patch_level']
			self.patch_size = f['coords'].attrs['patch_size']
			self.length = len(dset)
		self.summary()
			
	def __len__(self):
		return self.length
	def summary(self):
		hdf5_file = h5py.File(self.file_path, "r")
		dset = hdf5_file['coords']
		for name, value in dset.attrs.items():
			print(name, value)
		print('\nfeature extraction settings')
		print('transformations: ', self.roi_transforms)
	def __getitem__(self, idx):
		with h5py.File(self.file_path,'r') as hdf5_file:
			coord = hdf5_file['coords'][idx]
		img = self.wsi.read_region(coord, self.patch_level, (self.patch_size, self.patch_size)).convert('RGB')
		img = self.roi_transforms(img)
		return {'img': img, 'coord': coord}

class Dataset_All_Bags(Dataset):
	def __init__(self, csv_path):
		self.df = pd.read_csv(csv_path)
	
	def __len__(self):
		return len(self.df)
	def __getitem__(self, idx):
		return self.df['slide_id'][idx]

def save_hdf5(output_path, asset_dict, attr_dict= None, mode='a', chunk_size=32):
    with h5py.File(output_path, mode) as file:
        for key, val in asset_dict.items():
            data_shape = val.shape
            if key not in file:
                data_type = val.dtype
                chunk_shape = (chunk_size, ) + data_shape[1:]
                maxshape = (None, ) + data_shape[1:]
                dset = file.create_dataset(key, shape=data_shape, maxshape=maxshape, chunks=chunk_shape, dtype=data_type)
                dset[:] = val
                if attr_dict is not None:
                    if key in attr_dict.keys():
                        for attr_key, attr_val in attr_dict[key].items():
                            dset.attrs[attr_key] = attr_val
            else:
                dset = file[key]
                dset.resize(len(dset) + data_shape[0], axis=0)
                dset[-data_shape[0]:] = val
    return output_path


def compute_w_loader(output_path, loader, model, verbose = 0):
	if verbose > 0:
		print(f'processing a total of {len(loader)} batches'.format(len(loader)))
	mode = 'w'
	for count, data in enumerate(tqdm(loader)):
		with torch.inference_mode():	
			batch = data['img']
			coords = data['coord'].numpy().astype(np.int32)
			batch = batch.to(device, non_blocking=True)
			features = model(batch)
			features = features.cpu().numpy().astype(np.float32)
			asset_dict = {'features': features, 'coords': coords}
			save_hdf5(output_path, asset_dict, attr_dict= None, mode=mode)
			mode = 'a'
	return output_path


parser = argparse.ArgumentParser(description='Feature Extraction Support UNI / DINOv2 / Resnet50')
parser.add_argument('--data_h5_dir', type=str, default=data_h5_dir)
parser.add_argument('--data_slide_dir', type=str, default=data_slide_dir)
parser.add_argument('--slide_ext', type=str, default= '.svs')
parser.add_argument('--csv_path', type=str, default=csv_path)
parser.add_argument('--feat_dir', type=str, default=feat_dir)
parser.add_argument('--model_name', type=str, default=model_name,
                    choices=["resnet50_trunc", "uni_v1", "conch_v1", "dinov2_vitl14_reg"])
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--no_auto_skip', default=False, action='store_true')

parser.add_argument('--target_patch_size', type=int, default=518)
args = parser.parse_args()

if __name__ == '__main__':
	print('initializing dataset')
	csv_path = args.csv_path
	if csv_path is None:
		raise NotImplementedError
	bags_dataset = Dataset_All_Bags(csv_path)
	
	os.makedirs(args.feat_dir, exist_ok=True)
	os.makedirs(os.path.join(args.feat_dir, 'pt_files'), exist_ok=True)
	os.makedirs(os.path.join(args.feat_dir, 'h5_files'), exist_ok=True)
	dest_files = os.listdir(os.path.join(args.feat_dir, 'pt_files'))

	
	model, img_transforms = get_encoder(args.model_name, target_img_size=args.target_patch_size)
	model.eval()  
	model = model.to(device)

	total = len(bags_dataset)
	loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}

	for bag_candidate_idx in tqdm(range(total)):
		slide_id = bags_dataset[bag_candidate_idx].split(args.slide_ext)[0]
		bag_name = slide_id+'.h5'
		h5_file_path = os.path.join(args.data_h5_dir, 'patches', bag_name)
		slide_file_path = os.path.join(args.data_slide_dir, slide_id+args.slide_ext)
		print('\nprogress: {}/{}'.format(bag_candidate_idx, total))
		print(slide_id)

		
		if not args.no_auto_skip and slide_id+'.pt' in dest_files:
			print('skipped {}'.format(slide_id))
			continue 

		output_path = os.path.join(args.feat_dir, 'h5_files', bag_name)
		time_start = time.time()
		wsi = openslide.open_slide(slide_file_path)
		dataset = Whole_Slide_Bag_FP(file_path=h5_file_path, 
							   		 wsi=wsi, 
									 img_transforms=img_transforms)
		loader = DataLoader(dataset=dataset, batch_size=args.batch_size, **loader_kwargs)
		output_file_path = compute_w_loader(output_path, loader = loader, model = model, verbose = 1)
		time_elapsed = time.time() - time_start
		print('\ncomputing features for {} took {} s'.format(output_file_path, time_elapsed))

		
		with h5py.File(output_file_path, "r") as file:
			features = file['features'][:]
			print('features size: ', features.shape)
			print('coordinates size: ', file['coords'].shape)
		features = torch.from_numpy(features)
		bag_base, _ = os.path.splitext(bag_name)
		torch.save(features, os.path.join(args.feat_dir, 'pt_files', bag_base+'.pt'))