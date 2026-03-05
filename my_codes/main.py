import os
import sys
from pathlib import Path

import itk
import numpy as np
import torch

# 动态添加 src 目录到 Python 路径，以便导入 icon_registration 和 unigradicon
# 获取当前脚本 (main.py) 的绝对路径
current_script_path = Path(__file__).resolve()
# 假设目录结构是: project_root/my_codes/main.py
# 那么 project_root 就是 current_script_path.parent.parent
project_root = current_script_path.parent.parent
local_src = project_root / "src"

if str(local_src) not in sys.path:
    print(f"Adding source path: {local_src}")
    sys.path.insert(0, str(local_src))

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import time

import icon_registration.itk_wrapper
from unigradicon import get_multigradicon, make_sim, preprocess


def rigid_then_affine_registration(fixed_img, moving_img):
    """
    使用 ITK-Elastix 执行级联配准 (先刚性后仿射) 以确保稳定性。
    
    参数:
        fixed_img: 固定图像 (参考图像)
        moving_img: 移动图像 (待配准图像)
    返回:
        warped_img: 配准后的图像
    """
    param_obj = itk.ParameterObject.New()

    # 1. 刚性配准步骤 (Rigid Step) - 仅允许旋转和平移
    rigid_map = param_obj.GetDefaultParameterMap("rigid")
    rigid_map["Metric"] = ["AdvancedMattesMutualInformation"] # 使用互信息作为相似度度量
    rigid_map["AutomaticTransformInitialization"] = ["true"]   # 自动初始化变换中心
    param_obj.AddParameterMap(rigid_map)

    # 2. 仿射配准步骤 (Affine Step) - 允许缩放和剪切
    affine_map = param_obj.GetDefaultParameterMap("affine")
    affine_map["Metric"] = ["AdvancedMattesMutualInformation"]
    param_obj.AddParameterMap(affine_map)

    # 执行配准
    # log_to_console=False 表示不在控制台打印详细的配准日志
    warped_img, _ = itk.elastix_registration_method(
        fixed_img, moving_img, parameter_object=param_obj, log_to_console=False
    )
    return warped_img


def match_geometry(source_img, reference_img, interpolate_mode="linear"):
    """
    重采样源图像以匹配参考图像的几何属性 (尺寸、间距、原点)。
    通常用于裁剪 (Cropping) 操作。
    
    参数:
        source_img: 源图像
        reference_img: 参考图像 (定义了目标几何空间)
        interpolate_mode: 插值模式，"linear" (线性，用于图像) 或 "nearest" (最近邻，用于标签)
    """
    if interpolate_mode == "nearest":
        interpolator = itk.NearestNeighborInterpolateImageFunction.New(source_img)
    else:
        interpolator = itk.LinearInterpolateImageFunction.New(source_img)

    return itk.resample_image_filter(
        source_img,
        use_reference_image=True,
        reference_image=reference_img,
        interpolator=interpolator,
    )


def deformable_registration(
    fixed_img,
    moving_img,
    moving_label=None,
    fixed_mod="mri",
    moving_mod="mri",
    similarity="lncc",
    finetune_steps=None,
    device="cuda",
):
    """
    执行非刚性/可变形配准 (使用 uniGradICON) 并变换图像和标签。
    这是流程中最核心的一步，用于精细对齐。
    
    参数:
        fixed_img: 固定图像 (通常是裁剪后的受试者图像)
        moving_img: 移动图像 (通常是眼部图谱模板)
        moving_label: 移动图像对应的标签图 (Segmentation Map)
        fixed_mod/moving_mod: 模态类型 ("mri" 或 "ct")
        similarity: 相似度度量 ("lncc", "lncc2", "mind")
        finetune_steps: 实例优化迭代次数
        device: 运行设备 ("cuda" 或 "cpu")
    """
    # 预处理图像 (归一化等)
    fixed_prep = preprocess(fixed_img, modality=fixed_mod)
    moving_prep = preprocess(moving_img, modality=moving_mod)

    # 加载预训练模型
    # 注意：在多进程中，每个进程都会加载自己的模型副本
    model = get_multigradicon(make_sim(similarity=similarity)).to(device).eval()

    # print("Running ICON registration... (正在运行 ICON 配准...)")
    # 计算变换场 phi_AB
    phi_AB, _ = icon_registration.itk_wrapper.register_pair(
        model, moving_prep, fixed_prep, finetune_steps=finetune_steps
    )

    # 将变换应用到移动图像 (Warping Image)
    warped_img = itk.resample_image_filter(
        moving_img,
        transform=phi_AB,
        interpolator=itk.LinearInterpolateImageFunction.New(moving_img),
        use_reference_image=True,
        reference_image=fixed_img,
    )

    warped_lbl = None
    if moving_label:
        # print("Warping labels... (正在变换标签...)")
        # 将变换应用到标签图 (Warping Labels) - 注意使用最近邻插值
        warped_lbl = itk.resample_image_filter(
            moving_label,
            transform=phi_AB,
            interpolator=itk.NearestNeighborInterpolateImageFunction.New(moving_label),
            use_reference_image=True,
            reference_image=fixed_img,
        )

    return warped_img, warped_lbl


def process_single_subject(args):
    """
    单个受试者的处理函数 (Worker Function)。
    为了支持多进程，必须将所有需要的参数打包传入，并在函数内部加载数据。
    """
    subject_path, out_dir, template_paths, config = args
    
    subject_id = subject_path.name.replace(".nii.gz", "")
    print(f"[{subject_id}] Starting processing... (开始处理)")
    
    start_time = time.time()

    # 解包配置
    finetune_steps = config['finetune_steps']
    similarity = config['similarity']
    device = config['device']
    subject_mod = config['subject_mod']
    template_mod = config['template_mod']

    # 解包路径
    path_template = template_paths['template']
    path_crop_ref = template_paths['crop_ref']
    path_moving = template_paths['moving']
    path_label = template_paths['label']

    # 定义输出路径
    out_rigid = out_dir / f"{subject_id}_01_rigid.nii.gz"
    out_rigid_crop = out_dir / f"{subject_id}_02_roi.nii.gz"
    out_final_reg = out_dir / f"{subject_id}_03_warped_template.nii.gz"
    out_final_lbl = out_dir / f"{subject_id}_04_final_label.nii.gz"

    try:
        # --- 加载模板数据 (每个进程独立加载) ---
        template_img = itk.imread(str(path_template), itk.F)
        
        if path_crop_ref and path_crop_ref.exists():
            template_crop_ref = itk.imread(str(path_crop_ref), itk.F)
        else:
            print(f"[{subject_id}] Warning: Crop reference missing.")
            return f"[{subject_id}] Failed: Crop ref missing"

        if path_moving and path_moving.exists():
            template_moving = itk.imread(str(path_moving), itk.F)
        else:
            print(f"[{subject_id}] Warning: Moving template missing.")
            return f"[{subject_id}] Failed: Moving template missing"

        if path_label and path_label.exists():
            template_labels = itk.imread(str(path_label), itk.F)
        else:
            print(f"[{subject_id}] Warning: Template labels missing.")
            return f"[{subject_id}] Failed: Template labels missing"

        # --- 加载受试者数据 ---
        subject_img = itk.imread(str(subject_path), itk.F)

        # --- Step 1: Rigid ---
        # print(f"[{subject_id}] Step 1: Rigid Registration")
        subject_rigid = rigid_then_affine_registration(template_img, subject_img)
        itk.imwrite(subject_rigid, str(out_rigid))

        # --- Step 2: Crop ---
        # print(f"[{subject_id}] Step 2: Cropping")
        subject_cropped = match_geometry(subject_rigid, template_crop_ref)
        itk.imwrite(subject_cropped, str(out_rigid_crop))

        # --- Step 3: Deformable ---
        # print(f"[{subject_id}] Step 3: Deformable Registration")
        step3_start = time.time()
        warped_template, warped_label = deformable_registration(
            fixed_img=subject_cropped,
            moving_img=template_moving,
            moving_label=template_labels,
            fixed_mod=subject_mod,
            moving_mod=template_mod,
            finetune_steps=finetune_steps,
            similarity=similarity,
            device=device,
        )
        step3_duration = time.time() - step3_start

        # --- Filtering & Saving ---
        valid_labels = [0, 2, 3, 6, 7, 8, 9]
        warped_label_np = itk.GetArrayFromImage(warped_label).astype(np.uint8)
        warped_label_np[~np.isin(warped_label_np, valid_labels)] = 0
        filtered_label = itk.GetImageFromArray(warped_label_np)
        filtered_label.CopyInformation(warped_label)

        itk.imwrite(warped_template, str(out_final_reg))
        itk.imwrite(filtered_label, str(out_final_lbl))
        
        elapsed = time.time() - start_time
        return f"[{subject_id}] Completed in {elapsed:.2f}s (Step 3: {step3_duration:.2f}s)"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"[{subject_id}] Error: {str(e)}"


def run_pipeline():
    parser = argparse.ArgumentParser(description="UniGradICON Registration Pipeline")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers (default: 1)")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    
    # 允许在 notebook 或其他环境中调用时不传参而不报错
    args, unknown = parser.parse_known_args()

    # --- 1. 定义输入路径 (Input Paths) ---
    current_dir = Path(__file__).parent.resolve()
    data_root = current_dir / "data"

    path_template = data_root / "inputs/mr_eye_mni152/0_tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
    path_template_crop_ref = data_root / "inputs/mr_eye_mni152/1_tpl-MNI152NLin2009cAsym_res-01_T1w_cropped.nii.gz"
    path_template_moving = data_root / "inputs/mr_eye_combined/0_template.nii.gz"
    path_template_label = data_root / "inputs/mr_eye_combined/1_max_prob_map.nii.gz"
    
    subjects_dir = data_root / "inputs/ixi-t2"
    out_dir = data_root / "outputs/ixi-t2-kong"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if not path_template.exists():
        print(f"Error: Template file not found: {path_template}")
        return
    if not subjects_dir.exists():
        print(f"Error: Subjects directory not found: {subjects_dir}")
        return

    # 打包路径和配置
    template_paths = {
        'template': path_template,
        'crop_ref': path_template_crop_ref,
        'moving': path_template_moving,
        'label': path_template_label
    }
    
    config = {
        'finetune_steps': 50,
        'similarity': "lncc2",
        'device': args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu',
        'subject_mod': "mri",
        'template_mod': "mri"
    }

    subject_files = sorted(subjects_dir.glob("*.nii.gz"))
    print(f"Found {len(subject_files)} subjects. Workers: {args.workers}, Device: {config['device']}")

    # 准备任务列表
    tasks = []
    for subject_path in subject_files:
        tasks.append((subject_path, out_dir, template_paths, config))

    # 并行执行
    if args.workers > 1:
        print(f"Starting parallel processing with {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            # 使用 map 获取结果，保持顺序
            for result in executor.map(process_single_subject, tasks):
                print(result)
    else:
        print("Starting sequential processing...")
        for task in tasks:
            print(process_single_subject(task))

    print("\nAll subjects processed. (所有受试者处理完毕)")


if __name__ == "__main__":
    # Windows 下多进程必须在 if __name__ == "__main__": 保护下运行
    # 设置 multiprocessing 启动方法，spawn 是 Windows 默认且唯一支持的
    # Linux 上默认是 fork，但涉及 CUDA 时最好用 spawn
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    run_pipeline()
