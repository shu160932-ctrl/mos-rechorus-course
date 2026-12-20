# -*- coding: UTF-8 -*-
"""MoS-ReChorus 实验批量运行脚本

用法（在任意目录执行）:
	python tools/run_full_experiments.py --stream A
	python tools/run_full_experiments.py --stream B
	python tools/run_full_experiments.py --stream all

按流划分是为了在两台/两个进程上并行，互不抢占 CPU：
	stream A: Grocery_and_Gourmet_Food 上的全部对比、消融、超参实验
	stream B: MovieLens-1M 上的全部对比实验
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
RUN_DIR = os.path.join(ROOT, 'full_run')
LOG_DIR = os.path.join(RUN_DIR, 'logs')

BASE = ['--num_workers', '0', '--history_max', '20', '--topk', '5,10',
		'--test_epoch', '0', '--metric', 'NDCG,HR', '--gpu=', '--save_final_results', '0',
		'--random_seed', '0', '--batch_size', '256', '--eval_batch_size', '256']

# 官方 Topk_Amazon 配置（超参与 ReChorus 文档保持一致）
BASE_MODELS = {
	'SASRec': ['--emb_size', '64', '--num_layers', '1', '--num_heads', '1', '--lr', '1e-4', '--l2', '1e-6'],
	'GRU4Rec': ['--emb_size', '64', '--hidden_size', '100', '--lr', '1e-3', '--l2', '1e-4'],
	'ComiRec': ['--emb_size', '64', '--attn_size', '8', '--K', '4', '--add_pos', '1',
				'--lr', '1e-3', '--l2', '1e-6'],
}

MOS_ARGS = ['--emb_size', '64', '--num_heads', '1', '--lr', '1e-4', '--l2', '1e-6',
			'--n_experts', '3', '--top_k', '1', '--theme_dim', '64', '--theme_temp', '0.1',
			'--window_size', '8', '--stride', '4', '--ema_gamma', '0.999',
			'--alpha_i', '0.25', '--alpha_w', '0.25']


def tasks():
	res = []
	# ---------------- MovieLens-1M ----------------
	ml = 'MovieLens_1M'
	for name, params in BASE_MODELS.items():
		res.append(dict(tag='{}__{}'.format(name, ml), model=name, dataset=ml,
						args=params + ['--epoch', '18', '--early_stop', '5']))
	res.append(dict(tag='MoS__{}'.format(ml), model='MoS', dataset=ml,
					args=MOS_ARGS + ['--warmup_epoch', '4', '--expert_warmup_epoch', '2',
									 '--epoch', '18', '--early_stop', '5']))
	# ---------------- Grocery_and_Gourmet_Food ----------------
	gf = 'Grocery_and_Gourmet_Food'
	for name, params in BASE_MODELS.items():
		res.append(dict(tag='{}__{}'.format(name, gf), model=name, dataset=gf,
						args=params + ['--epoch', '40', '--early_stop', '10']))
	res.append(dict(tag='MoS__{}'.format(gf), model='MoS', dataset=gf,
					args=MOS_ARGS + ['--warmup_epoch', '5', '--expert_warmup_epoch', '3',
									 '--epoch', '40', '--early_stop', '10']))
	# 消融：去掉物品专家 / 去掉窗口专家（与主实验保持相同训练预算，保证可比）
	res.append(dict(tag='MoS-noItem__{}'.format(gf), model='MoS', dataset=gf,
					args=MOS_ARGS + ['--use_item', '0', '--warmup_epoch', '5',
									 '--expert_warmup_epoch', '3', '--epoch', '40', '--early_stop', '10']))
	res.append(dict(tag='MoS-noWindow__{}'.format(gf), model='MoS', dataset=gf,
					args=MOS_ARGS + ['--use_window', '0', '--warmup_epoch', '5',
									 '--expert_warmup_epoch', '3', '--epoch', '40', '--early_stop', '10']))
	# 融合权重敏感性
	for a in ['0.15', '0.35']:
		res.append(dict(tag='MoS-a{}__{}'.format(a, gf), model='MoS', dataset=gf,
						args=[x if x != '0.25' else a for x in MOS_ARGS] +
							 ['--warmup_epoch', '5', '--expert_warmup_epoch', '3',
							  '--epoch', '40', '--early_stop', '10']))
	return res


def stream_of(task):
	if task['dataset'] == 'MovieLens_1M':
		return 'B'
	return 'A'


def is_done(tag):
	"""若对应日志已输出测试结果，则视为完成，不再重跑。"""
	log_path = os.path.join(LOG_DIR, tag + '.log')
	if not os.path.exists(log_path):
		return False
	try:
		with open(log_path, encoding='utf-8', errors='ignore') as f:
			return 'Test After Training' in f.read()
	except Exception:
		return False


def run(task):
	model = 'MoSFull' if task['model'] == 'MoS' else task['model']
	run_log = os.path.join(LOG_DIR, task['tag'] + '.metrics.log')
	checkpoint = os.path.join(RUN_DIR, 'models', task['tag'], task['tag'] + '.pt')
	cmd = [sys.executable, 'main.py', '--model_name', model,
		   '--dataset', task['dataset'], '--path', '../data',
		   '--log_file', run_log, '--model_path', checkpoint] + BASE + task['args']
	env = dict(os.environ)
	env['PYTHONIOENCODING'] = 'utf-8'
	env['OMP_NUM_THREADS'] = '6'
	log_path = os.path.join(LOG_DIR, task['tag'] + '.log')
	print('[RUN] {}'.format(task['tag']), flush=True)
	start = time.time()
	with open(log_path, 'w', encoding='utf-8') as f:
		proc = subprocess.run(cmd, cwd=SRC, stdout=f, stderr=subprocess.STDOUT, env=env)
	elapsed = time.time() - start
	status = 'ok' if proc.returncode == 0 else 'fail({})'.format(proc.returncode)
	print('[END] {} {} {:.1f}s'.format(task['tag'], status, elapsed), flush=True)
	return dict(tag=task['tag'], model=task['model'], dataset=task['dataset'],
				status=status, seconds=elapsed, log=log_path)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--stream', choices=('A', 'B', 'all'), default='A')
	parser.add_argument('--filter', type=str, default='',
						help='只运行 tag 包含该子串的实验，例如 --filter MoS')
	args = parser.parse_args()
	os.makedirs(LOG_DIR, exist_ok=True)
	all_tasks = tasks()
	if args.filter:
		all_tasks = [t for t in all_tasks if args.filter in t['tag']]
	if args.stream != 'all':
		all_tasks = [t for t in all_tasks if stream_of(t) == args.stream]
	records = []
	for t in all_tasks:
		if is_done(t['tag']):
			print('[SKIP] {} (already has test result)'.format(t['tag']), flush=True)
			records.append(dict(tag=t['tag'], model=t['model'], dataset=t['dataset'],
								status='skipped', seconds=0, log=os.path.join(LOG_DIR, t['tag'] + '.log')))
			continue
		records.append(run(t))
		with open(os.path.join(RUN_DIR, 'timing_{}.json'.format(args.stream)), 'w',
				  encoding='utf-8') as f:
			json.dump(records, f, ensure_ascii=False, indent=2)
	if any(record['status'].startswith('fail') for record in records):
		raise SystemExit(1)


if __name__ == '__main__':
	main()
