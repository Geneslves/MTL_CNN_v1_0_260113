#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AdvancedSpectralCNN 命令行工具
整合训练和维护功能的统一入口
"""

import argparse
import sys
import os
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
import platform


class ProjectManager:
    """项目管理工具"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.results_dir = self.project_root / "results" / "cross_validation"
        
    def setup_encoding(self):
        """设置UTF-8编码（Windows兼容）"""
        if platform.system() == 'Windows':
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                kernel32.SetConsoleOutputCP(65001)
                kernel32.SetConsoleCP(65001)
            except:
                pass
    
    def clean_cache(self, dry_run=False):
        """清理Python缓存"""
        print("\n[1] 清理Python缓存文件...")
        total_freed = 0
        
        # 清理 __pycache__
        for pycache in self.project_root.rglob('__pycache__'):
            size_mb = sum(f.stat().st_size for f in pycache.rglob('*') if f.is_file()) / 1024 / 1024
            if dry_run:
                print(f"[预览] 将删除: {pycache.relative_to(self.project_root)} ({size_mb:.2f} MB)")
            else:
                shutil.rmtree(pycache, ignore_errors=True)
                print(f"[OK] 已删除: {pycache.relative_to(self.project_root)} ({size_mb:.2f} MB)")
            total_freed += size_mb
        
        # 清理 .pyc 文件
        pyc_files = list(self.project_root.rglob('*.pyc'))
        if pyc_files:
            for pyc in pyc_files:
                if dry_run:
                    print(f"[预览] 将删除: {pyc.relative_to(self.project_root)}")
                else:
                    pyc.unlink(missing_ok=True)
            print(f"[OK] 已删除 {len(pyc_files)} 个 .pyc 文件")
        
        return total_freed
    
    def clean_logs(self, dry_run=False):
        """清理日志文件"""
        print("\n[2] 清理日志文件...")
        total_freed = 0
        
        log_files = list(self.project_root.glob('*.log'))
        for log in log_files:
            size_mb = log.stat().st_size / 1024 / 1024
            if dry_run:
                print(f"[预览] 将删除: {log.name} ({size_mb:.2f} MB)")
            else:
                log.unlink()
                print(f"[OK] 已删除: {log.name} ({size_mb:.2f} MB)")
            total_freed += size_mb
        
        return total_freed
    
    def clean_old_results(self, keep=2, dry_run=False):
        """清理旧训练结果"""
        print("\n[3] 清理旧训练结果...")
        total_freed = 0
        
        if not self.results_dir.exists():
            print("[OK] 结果目录不存在，跳过")
            return 0
        
        # 保留的目录
        keep_names = {'latest', 'archive'}
        
        # 获取所有时间戳目录
        all_dirs = [d for d in self.results_dir.iterdir() 
                   if d.is_dir() and d.name not in keep_names 
                   and d.name[0].isdigit()]
        
        # 按时间排序
        all_dirs.sort(key=lambda x: x.name, reverse=True)
        
        # 保留最新的N个
        to_delete = all_dirs[keep:]
        
        print(f"发现 {len(all_dirs)} 个训练结果目录，保留最新 {keep} 个")
        
        for dir_path in to_delete:
            size_mb = sum(f.stat().st_size for f in dir_path.rglob('*') if f.is_file()) / 1024 / 1024
            if dry_run:
                print(f"[预览] 将删除: {dir_path.name} ({size_mb:.2f} MB)")
            else:
                shutil.rmtree(dir_path, ignore_errors=True)
                print(f"[OK] 已删除: {dir_path.name} ({size_mb:.2f} MB)")
            total_freed += size_mb
        
        return total_freed
    
    def _dir_size_mb(self, path: Path) -> float:
        """计算目录大小(MB)"""
        if not path.exists():
            return 0.0
        return sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) / 1024 / 1024

    def deep_clean(self, dry_run=False):
        """深度清理：删除大体积旧流水线与未使用的增强数据"""
        print("\n[4] 深度清理 (大体积与冗余产物)...")
        total_freed = 0.0

        # 1) 删除 data/processed 下的 *_aug.npy
        aug_files = list((self.project_root / 'data' / 'processed').glob('*_aug.npy'))
        if aug_files:
            size_mb = sum(p.stat().st_size for p in aug_files) / 1024 / 1024
            if dry_run:
                for p in aug_files:
                    print(f"[预览] 将删除: {p.relative_to(self.project_root)}")
            else:
                for p in aug_files:
                    p.unlink(missing_ok=True)
                print(f"✓ 已删除 *_aug.npy 文件 ({size_mb:.1f} MB)")
            total_freed += size_mb

        # 2) 删除 results/augmentation_comparison
        aug_cmp = self.project_root / 'results' / 'augmentation_comparison'
        if aug_cmp.exists():
            size_mb = self._dir_size_mb(aug_cmp)
            if dry_run:
                print(f"[预览] 将删除: {aug_cmp.relative_to(self.project_root)} ({size_mb:.1f} MB)")
            else:
                shutil.rmtree(aug_cmp, ignore_errors=True)
                print(f"✓ 已删除: results/augmentation_comparison ({size_mb:.1f} MB)")
            total_freed += size_mb

        # 3) 删除 results/cross_validation/archive
        cv_archive = self.results_dir / 'archive'
        if cv_archive.exists():
            size_mb = self._dir_size_mb(cv_archive)
            if dry_run:
                print(f"[预览] 将删除: {cv_archive.relative_to(self.project_root)} ({size_mb:.1f} MB)")
            else:
                shutil.rmtree(cv_archive, ignore_errors=True)
                print(f"✓ 已删除: results/cross_validation/archive ({size_mb:.1f} MB)")
            total_freed += size_mb

        # 4) 删除 results/single_training（旧流水线）
        single_training = self.project_root / 'results' / 'single_training'
        if single_training.exists():
            size_gb = self._dir_size_mb(single_training) / 1024
            if dry_run:
                print(f"[预览] 将删除: {single_training.relative_to(self.project_root)} (~{size_gb:.1f} GB)")
            else:
                shutil.rmtree(single_training, ignore_errors=True)
                print(f"✓ 已删除: results/single_training (~{size_gb:.1f} GB)")
            total_freed += size_gb * 1024

        return total_freed

    def run_cleanup(self, cache=False, logs=False, old_results=False, all_clean=False, deep=False, dry_run=False):
        """运行清理任务"""
        self.setup_encoding()
        
        print("=" * 80)
        print(" AdvancedSpectralCNN 项目清理工具")
        print("=" * 80)
        
        if dry_run:
            print("\n[!] 预览模式：不会实际删除文件\n")
        
        total_freed = 0
        
        if cache or all_clean:
            total_freed += self.clean_cache(dry_run)
        
        if logs or all_clean:
            total_freed += self.clean_logs(dry_run)
        
        if old_results or all_clean:
            total_freed += self.clean_old_results(keep=2, dry_run=dry_run)

        if deep or all_clean:
            total_freed += self.deep_clean(dry_run)
        
        # 显示摘要
        print("\n" + "=" * 80)
        print(" 清理摘要")
        print("=" * 80)
        
        if dry_run:
            print(f"\n⚠️  预览模式：未实际删除文件")
            print(f"预计释放空间: {total_freed:.2f} MB")
        else:
            print(f"\n✅ 清理完成！")
            print(f"已释放空间: {total_freed:.2f} MB")
        
        # 显示当前状态
        print("\n当前项目状态:")
        pycache_exists = any(self.project_root.rglob('__pycache__'))
        log_count = len(list(self.project_root.glob('*.log')))
        result_count = len([d for d in self.results_dir.iterdir() 
                           if d.is_dir() and d.name[0].isdigit()]) if self.results_dir.exists() else 0
        
        print(f"  - Python缓存: {'存在' if pycache_exists else '已清理'}")
        print(f"  - 日志文件: {log_count} 个")
        print(f"  - 训练结果: {result_count} 个")
        
        if not (cache or logs or old_results or deep or all_clean):
            print("\n使用说明:")
            print("  python manage.py clean --cache        # 仅清理Python缓存")
            print("  python manage.py clean --logs         # 仅清理日志文件")
            print("  python manage.py clean --old-results  # 仅清理旧训练结果")
            print("  python manage.py clean --deep         # 深度清理：删除大体积冗余")
            print("  python manage.py clean --all          # 清理全部（含深度清理）")
            print("  python manage.py clean --all --dry-run # 预览模式（不实际删除）")
            print("")
            print("建议定期运行: python manage.py clean --cache --old-results")
        
        print()
    
    def run_training(self, args):
        """运行训练"""
        self.setup_encoding()
        
        print("=" * 80)
        print(" AdvancedSpectralCNN - 土壤成分预测")
        print("=" * 80)
        
        # 检查是否是多任务模式
        if args.multitask:
            print("\n🔬 多任务模式：同时预测多个土壤成分")
            print("  预测任务:", ', '.join(args.tasks))
            print()
            
            # 运行多任务训练
            cmd = [sys.executable, str(self.project_root / "src" / "multitask_training.py")]
            
            # 添加任务选择参数
            if args.tasks:
                cmd.append('--tasks')
                cmd.extend(args.tasks)
            
            # 添加训练参数
            if args.epochs:
                cmd.extend(['--epochs', str(args.epochs)])
            if args.batch_size:
                cmd.extend(['--batch_size', str(args.batch_size)])
            if args.n_splits:
                cmd.extend(['--n_splits', str(args.n_splits)])
            if args.random_seed:
                cmd.extend(['--random_seed', str(args.random_seed)])
            if args.patience:
                cmd.extend(['--patience', str(args.patience)])
            if args.lr:
                cmd.extend(['--lr', str(args.lr)])
            if args.weight_decay:
                cmd.extend(['--weight_decay', str(args.weight_decay)])
            if args.dropout:
                cmd.extend(['--dropout', str(args.dropout)])
            
        else:
            print("\n支持预测目标:")
            print("  - K_value        - K值（默认）")
            print("  - nitrogen       - 氮含量")
            print("  - phosphorus     - 磷含量")
            print("  - organic_matter - 有机质")
            print("\n提示: 使用 --multitask 可同时预测多个指标")
            print()
            
            # 构建单任务训练命令
            cmd = [sys.executable, str(self.project_root / "src" / "cross_validation_training.py")]
            
            # 添加参数
            if args.target:
                cmd.extend(['--target', args.target])
            if getattr(args, 'model', None):
                cmd.extend(['--model', args.model])
            if args.epochs:
                cmd.extend(['--epochs', str(args.epochs)])
            if args.batch_size:
                cmd.extend(['--batch_size', str(args.batch_size)])
            if args.n_splits:
                cmd.extend(['--n_splits', str(args.n_splits)])
            if args.random_seed:
                cmd.extend(['--random_seed', str(args.random_seed)])
            if args.patience:
                cmd.extend(['--patience', str(args.patience)])
            if args.fold:
                cmd.extend(['--fold', str(args.fold)])
            # 透传新增覆盖参数
            if args.lr:
                cmd.extend(['--lr', str(args.lr)])
            if args.weight_decay:
                cmd.extend(['--weight_decay', str(args.weight_decay)])
            if args.dropout:
                cmd.extend(['--dropout', str(args.dropout)])
            if args.loss:
                cmd.extend(['--loss', args.loss])
            if getattr(args, 'no_augmentation', False):
                cmd.append('--no_augmentation')
        
        print("启动训练...\n")
        
        # 运行训练
        result = subprocess.run(cmd)
        
        if result.returncode == 0:
            print("\n" + "=" * 80)
            print("✅ 训练完成！")
            print("=" * 80)
            print("\n查看结果:")
            print("  - 可视化: explorer results\\cross_validation\\latest\\visualizations")
            print("  - 报告: code results\\cross_validation\\latest\\reports\\CV_REPORT.md")
            print()
        else:
            print("\n[X] 训练失败，请查看错误信息")
            sys.exit(result.returncode)

    def show_status(self):
        """显示项目状态与目录占用"""
        self.setup_encoding()
        print("=" * 80)
        print(" AdvancedSpectralCNN - 项目状态")
        print("=" * 80)

        # 关键目录
        data_proc = self.project_root / 'data' / 'processed'
        cv_latest = self.results_dir / 'latest'

        sizes = {
            'data/processed': self._dir_size_mb(data_proc),
            'results/cross_validation/latest': self._dir_size_mb(cv_latest),
            'results/cross_validation': self._dir_size_mb(self.results_dir),
        }

        print("\n目录占用:")
        for k, v in sizes.items():
            unit = 'MB'
            val = v
            if v >= 1024:
                unit = 'GB'
                val = v / 1024
            print(f"  - {k:<35} {val:>7.2f} {unit}")

        # 结果目录统计
        if self.results_dir.exists():
            runs = [d.name for d in self.results_dir.iterdir() if d.is_dir() and d.name[:1].isdigit()]
            runs.sort(reverse=True)
            print(f"\n交叉验证结果目录: 共 {len(runs)} 个")
            if runs:
                print("  最近: " + ", ".join(runs[:2]))

        print("\n建议:")
        print("  - 定期运行: python manage.py clean --cache --old-results")
        print("  - 磁盘压力大时加上 --deep 进行深度清理")
        print()

    def run_verify(self):
        """运行环境与数据快速验证脚本"""
        self.setup_encoding()
        print("运行环境与数据快速验证...")
        script = self.project_root / 'scripts' / 'quick_verify.py'
        if not script.exists():
            print("未找到 quick_verify.py")
            return 1
        result = subprocess.run([sys.executable, str(script)])
        return result.returncode
    
    def run_generate(self, args):
        """生成预增强数据"""
        self.setup_encoding()
        print("\n生成预增强数据...")
        
        script = self.project_root / 'scripts' / 'generate_augmented_data.py'
        if not script.exists():
            print(f"❌ 未找到生成脚本: {script}")
            return 1
        
        # 构建命令
        cmd = [sys.executable, str(script)]
        
        if args.all:
            cmd.append('--all')
        elif args.components:
            cmd.extend(['--components'] + args.components)
        else:
            print("❌ 必须指定 --components 或 --all")
            return 1
        
        if args.multiplier != 1:
            cmd.extend(['--multiplier', str(args.multiplier)])
        
        if args.data_dir:
            cmd.extend(['--data-dir', args.data_dir])
        
        if args.config:
            cmd.extend(['--config', args.config])

        if getattr(args, 'source', None):
            cmd.extend(['--source', args.source])
        
        # 执行生成
        result = subprocess.run(cmd)
        return result.returncode


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='AdvancedSpectralCNN 项目管理工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 运行训练
  python manage.py train
  python manage.py train --target K_value
  python manage.py train --target nitrogen --epochs 150
  
  # 生成预增强数据
  python manage.py generate --all
  python manage.py generate --components N P K
  python manage.py generate --components K --multiplier 2
  
  # 清理项目
  python manage.py clean --cache
  python manage.py clean --old-results
  python manage.py clean --all --dry-run
  
  # 查看帮助
  python manage.py train --help
  python manage.py generate --help
  python manage.py clean --help
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='运行模型训练')
    train_parser.add_argument('--target', type=str, default='K_value',
                             choices=['K_value', 'nitrogen', 'phosphorus', 'organic_matter'],
                             help='预测目标（默认: K_value）')
    train_parser.add_argument('--multitask', action='store_true', 
                             help='🆕 多任务模式：同时预测N、P、K、有机质等多个指标')
    train_parser.add_argument('--tasks', nargs='+', 
                             choices=['N', 'P', 'K', 'OM'],
                             default=['N', 'P', 'K', 'OM'],
                             help='多任务模式下要预测的指标（默认: N P K OM）')
    train_parser.add_argument('--n_splits', type=int, default=5, help='K-Fold折数（默认: 5）')
    train_parser.add_argument('--random_seed', type=int, default=42, help='随机种子（默认: 42）')
    train_parser.add_argument('--fold', type=int, help='只运行指定的fold (1-based)，用于调试')
    train_parser.add_argument('--epochs', type=int, default=100, help='训练轮数（默认: 100）')
    train_parser.add_argument('--batch_size', type=int, default=32, help='批次大小（默认: 32）')
    train_parser.add_argument('--patience', type=int, default=15, help='早停patience（默认: 15）')
    train_parser.add_argument('--model', type=str, default='lightweight',
                             choices=['lightweight', 'ultra_lightweight', 'advanced', 'nir_only', 'raman_only'],
                             help='模型类型（默认: lightweight；nir_only/raman_only用于消融实验）')
    # 新增快速覆盖参数
    train_parser.add_argument('--lr', type=float, help='学习率覆盖')
    train_parser.add_argument('--weight_decay', type=float, help='权重衰减覆盖')
    train_parser.add_argument('--dropout', type=float, help='Dropout率覆盖')
    train_parser.add_argument('--loss', type=str, choices=['mse', 'smoothl1'], help='损失函数选择')
    train_parser.add_argument('--no-augmentation', action='store_true', help='禁用数据增强')
    
    # 清理命令
    clean_parser = subparsers.add_parser('clean', help='清理项目文件')
    clean_parser.add_argument('--cache', action='store_true', help='清理Python缓存')
    clean_parser.add_argument('--logs', action='store_true', help='清理日志文件')
    clean_parser.add_argument('--old-results', action='store_true', help='清理旧训练结果')
    clean_parser.add_argument('--deep', action='store_true', help='深度清理（删除大体积冗余）')
    clean_parser.add_argument('--all', action='store_true', help='清理全部（含深度清理）')
    clean_parser.add_argument('--dry-run', action='store_true', help='预览模式（不实际删除）')
    
    # 生成命令
    generate_parser = subparsers.add_parser('generate', help='生成预增强数据')
    generate_parser.add_argument('--components', nargs='+', choices=['N', 'P', 'K', 'OM'],
                                help='指定要生成的成分（可多选）')
    generate_parser.add_argument('--all', action='store_true',
                                help='生成所有成分的预增强数据')
    generate_parser.add_argument('--multiplier', type=int, default=1,
                                help='增强倍数（默认1，即与原数据相同数量）')
    generate_parser.add_argument('--data-dir', default='data/processed',
                                help='数据目录路径（默认: data/processed）')
    generate_parser.add_argument('--config', default='configs/config.yaml',
                                help='配置文件路径（默认: configs/config.yaml）')
    generate_parser.add_argument('--source', default='clean', choices=['clean', 'original'],
                                help='数据源：clean(默认, *_clean.npy) 或 original(*.npy)')

    # 状态命令
    status_parser = subparsers.add_parser('status', help='显示项目状态与磁盘占用')

    # 验证命令
    verify_parser = subparsers.add_parser('verify', help='运行环境与数据快速验证')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(0)
    
    manager = ProjectManager()
    
    if args.command == 'train':
        manager.run_training(args)
    elif args.command == 'generate':
        rc = manager.run_generate(args)
        sys.exit(rc)
    elif args.command == 'clean':
        manager.run_cleanup(
            cache=args.cache,
            logs=args.logs,
            old_results=args.old_results,
            all_clean=args.all,
            deep=args.deep,
            dry_run=args.dry_run
        )
    elif args.command == 'status':
        manager.show_status()
    elif args.command == 'verify':
        rc = manager.run_verify()
        sys.exit(rc)


if __name__ == '__main__':
    main()
