import time

import torch
import torch.utils.data
import numpy as np
import OpenEXR, Imath, array
import scipy.io
import math
import os.path as osp
import cv2

class Dataset(torch.utils.data.Dataset):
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
		mask = self.readMaskPano(self.root_path + relative_paths[2])
		depth = self.readDepthPano(self.root_path + relative_paths[1])
		rgb = rgb.astype(np.float32) / 255

		# Random flip
		if self.flip:
			if torch.randint(2, size=(1,))[0].item() == 0:
				rgb = np.flip(rgb, axis=1)
				depth = np.flip(depth, axis=1)
				mask = np.flip(mask, axis=1)

		# Random horizontal rotate
		if self.rotate:
			dx = torch.randint(rgb.shape[1], size=(1,))[0].item()
			dx = dx // (rgb.shape[1] // 4) * (rgb.shape[1] // 4)
			rgb = np.roll(rgb, dx, axis=1)
			depth = np.roll(depth, dx, axis=1)
			mask = np.roll(mask, dx, axis=1)

		# Random gamma augmentation
		if self.permute_color:
			if torch.randint(4, size=(1,))[0].item() == 0:
				idx = np.random.permutation(3)
				rgb = rgb[:, :, idx]

		depth = np.expand_dims(depth, 0)
		mask = np.expand_dims(mask, 0)

		# Convert to torch format
		rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()  # depth
		depth = torch.from_numpy(depth.copy()).float()
		mask = torch.from_numpy(mask.copy()).float()

		mask = torch.zeros_like(mask).float()

		# Return the set of pano data
		return rgb, depth, mask

	def __len__(self):
		'''Return the size of this dataset'''
		return len(self.image_list)

	def readRGBPano(self, path):
		'''Read RGB and normalize to [0,1].'''
		rgb = cv2.imread(path)
		if rgb is None:
			rgb = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags=cv2.IMREAD_COLOR)
		# rgb = np.zeros((self.pano_h, self.pano_w, 3), dtype=np.uint8)
		# rgb = cv2.resize(rgb, (self.pano_w, self.pano_h), interpolation=cv2.INTER_AREA)
		H_c, W_c = rgb.shape[:2]  # Cassini图片的高度（行）、宽度（列）

		# 2. 生成ERP像素坐标矩阵（u_e：水平坐标（列），v_e：垂直坐标（行））
		u_e = np.arange(self.pano_w, dtype=np.float32)  # 0 ~ erp_width-1
		v_e = np.arange(self.pano_h, dtype=np.float32)  # 0 ~ erp_height-1
		u_e, v_e = np.meshgrid(u_e, v_e)  # 生成网格（shape: (erp_height, erp_width)）

		# 3. ERP像素→球面角（φ_e：纬度，λ_e：经度）
		φ_e = (v_e * math.pi / self.pano_h) - math.pi / 2  # 范围：[-π/2, π/2]
		λ_e = (u_e * 2 * math.pi / self.pano_w) - math.pi  # 范围：[-π, π]

		# 4. ERP球面角→Cassini球面角（φ_c, θ_c）
		A = np.cos(φ_e) * np.cos(λ_e)  # sinφ_c = A（x轴相等）
		B = np.sin(φ_e)  # cosφ_c sinθ_c = B（y轴相等）
		C = np.cos(φ_e) * np.sin(λ_e)  # cosφ_c cosθ_c = C（z轴相等）

		# 计算φ_c（范围：[-π/2, π/2]，处理数值精度问题）
		φ_c = np.arcsin(A)
		φ_c[A >= 1] = math.pi / 2  # 避免A>1导致的 ValueError
		φ_c[A <= -1] = -math.pi / 2

		# 计算θ_c（范围：[-π, π]，用arctan2获取正确象限）
		θ_c = np.arctan2(B, C)

		# 5. Cassini球面角→像素坐标（u_c：水平坐标（列），v_c：垂直坐标（行））
		u_c = (φ_c + math.pi / 2) * W_c / math.pi  # 范围：[0, W_c-1]
		v_c = (θ_c + math.pi) * H_c / (2 * math.pi)  # 范围：[0, H_c-1]

		# 6. 边界处理（防止u_c/v_c超出Cassini图片范围）
		u_c = np.clip(u_c, 0, W_c - 1)
		v_c = np.clip(v_c, 0, H_c - 1)

		# 7. 用cv2.remap进行双线性插值（高效重采样）
		# map_x: ERP像素→Cassini水平坐标（列）；map_y: ERP像素→Cassini垂直坐标（行）
		map_x = u_c.astype(np.float32)
		map_y = v_c.astype(np.float32)
		rgb= cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR)

		return rgb

	def readDepthtry(self, path):
		max_retries = 5
		retry_delay = 10
		for attempt in range(max_retries):
			try:
				data = np.load(path)
				image_array = data['arr_0']
				return image_array
			except Exception as e:
				error_msg = f"第{attempt + 1}次尝试失败:{str(e)}"
				print(error_msg)
				if attempt < max_retries - 1:
					time.sleep(retry_delay)
				else:
					raise RuntimeError("仍无法读取")

	def readDepthPano(self, path):
		# return self.read_exr(path)[...,0].astype(np.float32)
		# mat_content = np.load(path, allow_pickle=True)
		# depth_img = mat_content['depth']
		# return depth_img.astype(np.float32)

		# image_array = self.readDepthtry(path)

		data = np.load(path)
		image_array = data['arr_0']

		H_c, W_c = image_array.shape[:2]  # Cassini图片的高度（行）、宽度（列）

		# 2. 生成ERP像素坐标矩阵（u_e：水平坐标（列），v_e：垂直坐标（行））
		u_e = np.arange(self.pano_w, dtype=np.float32)  # 0 ~ erp_width-1
		v_e = np.arange(self.pano_h, dtype=np.float32)  # 0 ~ erp_height-1
		u_e, v_e = np.meshgrid(u_e, v_e)  # 生成网格（shape: (erp_height, erp_width)）

		# 3. ERP像素→球面角（φ_e：纬度，λ_e：经度）
		φ_e = (v_e * math.pi / self.pano_h) - math.pi / 2  # 范围：[-π/2, π/2]
		λ_e = (u_e * 2 * math.pi / self.pano_w) - math.pi  # 范围：[-π, π]

		# 4. ERP球面角→Cassini球面角（φ_c, θ_c）
		A = np.cos(φ_e) * np.cos(λ_e)  # sinφ_c = A（x轴相等）
		B = np.sin(φ_e)  # cosφ_c sinθ_c = B（y轴相等）
		C = np.cos(φ_e) * np.sin(λ_e)  # cosφ_c cosθ_c = C（z轴相等）

		# 计算φ_c（范围：[-π/2, π/2]，处理数值精度问题）
		φ_c = np.arcsin(A)
		φ_c[A >= 1] = math.pi / 2  # 避免A>1导致的 ValueError
		φ_c[A <= -1] = -math.pi / 2

		# 计算θ_c（范围：[-π, π]，用arctan2获取正确象限）
		θ_c = np.arctan2(B, C)

		# 5. Cassini球面角→像素坐标（u_c：水平坐标（列），v_c：垂直坐标（行））
		u_c = (φ_c + math.pi / 2) * W_c / math.pi  # 范围：[0, W_c-1]
		v_c = (θ_c + math.pi) * H_c / (2 * math.pi)  # 范围：[0, H_c-1]

		# 6. 边界处理（防止u_c/v_c超出Cassini图片范围）
		u_c = np.clip(u_c, 0, W_c - 1)
		v_c = np.clip(v_c, 0, H_c - 1)

		# 7. 用cv2.remap进行双线性插值（高效重采样）
		# map_x: ERP像素→Cassini水平坐标（列）；map_y: ERP像素→Cassini垂直坐标（行）
		map_x = u_c.astype(np.float32)
		map_y = v_c.astype(np.float32)
		image_array = cv2.remap(image_array, map_x, map_y, interpolation=cv2.INTER_LINEAR)
		depth = np.log10(image_array + 1.0)

		return depth

	def readMaskPano(self, path):
		mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
		_, mask = cv2.threshold(mask, 200, 1, cv2.THRESH_BINARY)
		mask = cv2.resize(mask,(self.pano_w, self.pano_h))
		return mask



