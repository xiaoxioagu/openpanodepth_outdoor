import argparse
import os
import sys
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import numpy as np
import tqdm
import cv2
import matplotlib.pyplot as plt
import time
import torch.utils.data
import OpenEXR, Imath, array
import scipy.io
import math
import os.path as osp


from utils.common import config_loader
from model import Omnifusion_model, Unifuse_model, Bifusev2_self_model,Bifusev2_super_model,\
                     ACDNet_model, Bifusev3_model


def mkdirs(path):
    try:
        os.makedirs(path)
    except:
        pass


class New_Saver(object):
	def __init__(self, save_dir):
		self.idx = 0
		self.save_dir = os.path.join(save_dir, "results")
		if not os.path.exists(self.save_dir):
			mkdirs(self.save_dir)

		self.total_abs_error = 0
		self.total_abs_rel_error = 0
		self.total_rmse_error = 0
		self.total_rmse_log_error = 0
		self.count = 0

	def save(self, rgbs, pred_depths, depth_masks, opt, max, name):
		rgbs = rgbs.cpu().numpy().transpose(0, 2, 3, 1)
		depth_preds = pred_depths.cpu().numpy()

		parts = name.split('\\')
		if len(parts) < 2:
			return None

		second_string = parts[2]
		first_two_chars = second_string[:2]

		try:
			gt_depth_value = float(first_two_chars)
		except ValueError:
			gt_depth_value = None
			print(f"无法将 {first_two_chars} 转换为数字")

		if depth_masks is None:
			depth_masks = gt_depths != 0
		else:
			depth_masks = depth_masks.cpu().numpy()

		for i in range(rgbs.shape[0]):
			self.idx = self.idx + 1
			mkdirs(os.path.join(self.save_dir, '%04d' % (self.idx)))

			if opt.color == "color":
				cmap = plt.get_cmap("rainbow_r")
			else:
				cmap = plt.get_cmap("gray")

			depth_preds[i][0][depth_masks[i][0] == 1] = 1
			depth_pred = cmap(depth_preds[i][0].astype(np.float32))
			depth_pred = np.delete(depth_pred, 3, 2)
			depth_value = depth_preds[i][0][256][512]
			depth_value = depth_value * max
			depth_value = depth_value.cpu().numpy()
			depth_value = np.power(10, depth_value)

			if gt_depth_value is not None:
				abs_error = abs(depth_value - gt_depth_value)
				abs_rel_error = abs(depth_value - gt_depth_value) / gt_depth_value

				rmse_error = (depth_value - gt_depth_value) ** 2
				rmse_error = np.sqrt(rmse_error.mean())

				rmse_log_error = (np.log10(gt_depth_value) - np.log10(depth_value)) ** 2
				rmse_log_error = np.sqrt(rmse_log_error.mean())

				self.total_abs_error += abs_error
				self.total_abs_rel_error += abs_rel_error
				self.total_rmse_error += rmse_error
				self.total_rmse_log_error += rmse_log_error
				self.count += 1
			else:
				print("无法计算绝对误差")

			path = os.path.join(self.save_dir, '%04d' % (self.idx), '_depth_pred.jpg')
			cv2.imwrite(path, (depth_pred * 255).astype(np.uint8))

			rgb = (rgbs[i] * 255).astype(np.uint8)
			path = os.path.join(self.save_dir, '%04d' % (self.idx), '_rgb.jpg')
			cv2.imwrite(path, rgb[:, :, ::-1])
			brg_image = rgb[:, :, [0, 1, 2]]
			path = os.path.join(self.save_dir, '%04d' % (self.idx), '_brg.jpg')
			cv2.imwrite(path, brg_image)

	def average_abs_error(self):
		if self.count == 0:
			return 0
		return self.total_abs_error / self.count

	def average_abs_rel_error(self):
		if self.count == 0:
			return 0
		return self.total_abs_rel_error / self.count

	def average_rmse_error(self):
		if self.count == 0:
			return 0
		return self.total_rmse_error / self.count

	def average_rmse_log_error(self):
		if self.count == 0:
			return 0
		return self.total_rmse_log_error / self.count


class depth360(torch.utils.data.Dataset):
	'''PyTorch dataset module for effiicient loading'''

	def __init__(self,
				 root_path,
				 path_to_img_list,
				 rotate=False,
				 flip=False,
				 permute_color=False,
				 type="high"):

		# Set up a reader to load the panos
		self.root_path = root_path

		# Create tuples of inputs/GT
		self.image_list = np.loadtxt(path_to_img_list, dtype=str)
		# self.image_list = self.image_list[:200]

		# Max depth for GT
		# self.max_depth = 1.0
		# self.min_depth = 0.0
		self.rotate = rotate
		self.flip = flip
		self.permute_color = permute_color
		if type == "high":
			self.pano_w = 1024
			self.pano_h = 512
		else:
			self.pano_w = 512
			self.pano_h = 256

	def __getitem__(self, idx):
		'''Load the data'''

		# Select the panos to load
		relative_paths = self.image_list[idx]

		# Load the panos
		relative_basename = osp.splitext((relative_paths[0]))[0]
		basename = osp.splitext(osp.basename(relative_paths[0]))[0]
		rgb = self.readRGBPano(self.root_path + relative_paths[0])
		mask = self.readMaskPano(self.root_path + relative_paths[1])
		rgb = rgb.astype(np.float32) / 255

		mask = np.expand_dims(mask, 0)

		# Convert to torch format
		rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()  # depth
		mask = torch.from_numpy(mask.copy()).float()

		# mask = torch.zeros_like(mask).float()

		# Return the set of pano data
		return rgb, mask

	def __len__(self):
		'''Return the size of this dataset'''
		return len(self.image_list)

	def readRGBPano(self, path):
		'''Read RGB and normalize to [0,1].'''
		rgb = cv2.imread(path)
		if rgb is None:
			rgb = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags=cv2.IMREAD_COLOR)

		rgb = cv2.resize(rgb, (self.pano_w, self.pano_h), interpolation=cv2.INTER_AREA)

		return rgb

	def readMaskPano(self, path):
		mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
		_, mask = cv2.threshold(mask, 130, 1, cv2.THRESH_BINARY)
		mask = cv2.resize(mask,(self.pano_w, self.pano_h))
		return mask

class Test:
	def __init__(self, model_cfg,test_cfg, opt):
		self.model_cfg = model_cfg
		self.test_cfg = test_cfg
		self.opt = opt

		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.load_weights_folder = os.path.expanduser(self.model_cfg["load_checkpoint"])
		model_path = os.path.join(self.load_weights_folder)
		model_dict = torch.load(model_path, map_location=self.device)

		Net_dict = {"Omnifusion": Omnifusion_model,
                    "Unifuse": Unifuse_model,
                    "Bifusev2_self": Bifusev2_self_model,
                    "Bifusev2_super": Bifusev2_super_model,
                    "ACDNet": ACDNet_model,
					"Bifusev3": Bifusev3_model}
		Net = Net_dict[model_cfg["model"]]
		self.model = Net(model_cfg["base_config"])

		self.model.to(self.device)
		self.model_state_dict = self.model.state_dict()
		self.model.load_state_dict({k: v for k, v in model_dict.items() if k in self.model_state_dict})

		self.saver = New_Saver(os.path.join(self.test_cfg["save_path"], "test"))

	def test(self, test_dataloader):
		self.test_dataloader = test_dataloader
		self.model.eval()
		pbar = tqdm.tqdm(self.test_dataloader)
		for batch_idx, (rgb, mask) in enumerate(pbar):
			rgb, mask = rgb.cuda(), mask.cuda()

			with torch.no_grad():
				equi_outputs_list = self.model(rgb)
				equi_outputs = equi_outputs_list

				max_val, equi_outputs = self.toone(equi_outputs, mask)

				if batch_idx % 1 == 0:
					self.saver.save(rgb, equi_outputs, mask, self.opt, max_val,
									self.test_dataloader.dataset.image_list[batch_idx][0])

		# 计算并打印平均绝对误差
		avg_abs_error = self.saver.average_abs_error()
		avg_abs_rel_error = self.saver.average_abs_rel_error()
		avg_rmse_error = self.saver.average_rmse_error()
		avg_rmse_log_error = self.saver.average_rmse_log_error()
		print(f"平均绝对误差: {avg_abs_error}")
		print(f"平均绝对相对误差: {avg_abs_rel_error}")
		print(f"平均均方误差: {avg_rmse_error}")
		print(f"平均对数均方误差: {avg_rmse_log_error}")

	def toone(self, equi_outputs, mask):
		equi_outputs_masked = torch.where(mask == 1, equi_outputs,
										  torch.tensor(-float('inf'), device=equi_outputs.device))
		max_val = torch.max(equi_outputs_masked)

		equi_outputs_numpy = np.array(equi_outputs.cpu())

		# 归一化到0-1区间
		equi_outputs = equi_outputs / max_val
		print(max_val)


		return max_val, equi_outputs



def arg_parse():
	parser = argparse.ArgumentParser(description='Main program for OpenPano.')
	parser.add_argument('--config', type=str, default='D:\python_project\OpenPanoDepth\configs\outdoor\Bifusev2_off_test_mine_withoutsky.yaml',
						help="path of config file")
	parser.add_argument('--device', type=str, default='cuda', help="device to use for non-distributed mode.")
	parser.add_argument('--color', type=str, default='color', help="the result is color or gray")
	parser.add_argument("--gpu_devices", type=int, nargs="+", default=[0], help="available gpus")
	parser.add_argument('--seed', type=int, default=42, metavar='S',
						help='random seed (default: 1)')
	opt = parser.parse_args()
	return opt

def worker(opt,cfgs):
	random.seed(opt.seed)
	np.random.seed(opt.seed)
	torch.manual_seed(opt.seed)
	torch.cuda.manual_seed_all(opt.seed)

	model_cfg = cfgs['model_cfg']
	data_cfg = cfgs['data_cfg']
	worker_cfg = cfgs['worker_cfg']


	test_dataloader = load_Data(data_cfg)

	test = Test(model_cfg, worker_cfg, opt)
	test.test(test_dataloader)

def load_Data(data_cfg):
	datasets_dict = {"depth360": depth360}
	test_dataset = datasets_dict[data_cfg["name"]]
	test_dataloader = torch.utils.data.DataLoader(
		dataset=test_dataset(
			root_path=data_cfg["input_dir"],
			path_to_img_list=data_cfg["test_file"],
			type=data_cfg["type"]),
		batch_size=data_cfg["test_batch_size"],
		shuffle=False,
		num_workers=data_cfg["num_workers"],
		drop_last=True)
	return test_dataloader

if __name__ == '__main__':
	opt = arg_parse()
	cfgs = config_loader(opt.config)
	worker(opt,cfgs)