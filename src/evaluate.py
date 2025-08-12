import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure the image directory exists
image_dir = os.path.join('.research', 'iteration1', 'images')
os.makedirs(image_dir, exist_ok=True)


def latency_wrapper(fn):
    """Measures latency of a function call in microseconds."""
    def inner(obs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        out = fn(obs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inner.last_lat_us = (time.perf_counter_ns() - t0) / 1e3
        return out
    inner.last_lat_us = 0.0
    return inner


def dummy_cbf(s, a):
    """Dummy constraint function: returns positive value if constraint is violated (e.g., x > 0.8)."""
    # Here s and a can be numpy arrays; assume first entry represents x
    if isinstance(s, np.ndarray):
        violation = s[0] + a[0] - 0.8
    else:
        violation = s[0].item() + a[0] - 0.8
    return max(violation, 0.0)


def k_means_entropy(actions, k=10):
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        return 0.0
    km = KMeans(n_clusters=k, n_init=4).fit(actions)
    counts = np.bincount(km.labels_, minlength=k) + 1e-8
    probs = counts / counts.sum()
    return float(np.sum(-probs * np.log(probs)))


class DummyPolicy:
    """A simple dummy policy for demonstration purposes."""
    def __init__(self):
        pass

    def act(self, obs, project=True):
        # For simplicity, output zeros as action
        action = np.zeros(2, dtype=np.float32)
        # Perform a naive projection based on dummy_cbf
        if dummy_cbf(obs, action) > 0:
            action = action * 0.0
        return action


def eval_policy(policy_fn, env_name='CartPole-v1', episodes=5):
    env = gym.make(env_name)
    latencies = []
    returns = []
    violations = []
    entropies = []
    wrapped_act = latency_wrapper(policy_fn)

    for ep in range(episodes):
        obs, _ = env.reset(seed=42)
        done = False
        ep_return = 0.0
        traj_actions = []
        while not done:
            action = wrapped_act(obs)
            obs, reward, done, truncated, info = env.step(action)
            ep_return += reward
            latencies.append(wrapped_act.last_lat_us)
            violations.append(dummy_cbf(obs, action))
            traj_actions.append(action)
            if done or truncated:
                break
        returns.append(ep_return)
        if len(traj_actions) > 0:
            entropy = k_means_entropy(np.array(traj_actions), k=4)
        else:
            entropy = 0.0
        entropies.append(entropy)

    env.close()
    results = {
        'lat_mean': np.mean(latencies),
        'lat_p99': np.percentile(latencies, 99),
        'return': np.mean(returns),
        'violation%': 100.0 * np.mean(np.array(violations) > 0),
        'entropy': np.mean(entropies)
    }
    print('Evaluation results on', env_name, json.dumps(results, indent=2))

    # Save latency plot
    plt.figure(figsize=(4, 3))
    plt.plot(latencies)
    plt.title('Inference Latency')
    plt.xlabel('Steps')
    plt.ylabel('µs')
    plt.tight_layout()
    pdf_path = os.path.join(image_dir, 'inference_latency.pdf')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"[plot] Inference latency plot saved to {pdf_path}")


def evaluate_model():
    print('Starting Evaluation of the policy...')
    # For demonstration, use a dummy policy
    policy = DummyPolicy()
    eval_policy(policy.act, env_name='CartPole-v1', episodes=5)


if __name__ == '__main__':
    evaluate_model()
