import numpy as np

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.size = 0  # Initialize as integer
        

    def add(self, state, action, reward, next_state, done, log_prob):
        # Validate inputs
        # if not (isinstance(state, np.ndarray) and state.shape == self.state_shape):
        #     raise ValueError(f"State must be numpy array with shape {self.state_shape}")
        # if not (isinstance(next_state, np.ndarray) and next_state.shape == self.state_shape):
        #     raise ValueError(f"Next state must be numpy array with shape {self.state_shape}")
        # if not (isinstance(action, (int, np.integer)) and 0 <= action <= 2):
        #     raise ValueError("Action must be an integer in [0, 2]")
        # if not isinstance(reward, (int, float)) or not np.isfinite(reward):
        #     raise ValueError("Reward must be a finite number")
        # if not isinstance(done, bool):
        #     raise ValueError("Done must be a boolean")
        # if not isinstance(log_prob, (int, float)) or not np.isfinite(log_prob):
        #     raise ValueError("Log_prob must be a finite number")
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.size] = (state, action, reward, next_state, done, log_prob)
        self.size = (self.size + 1) % self.capacity

    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer has {len(self.buffer)} samples, need {batch_size} for sampling")
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones, log_probs = [], [], [], [], [], []
        for idx in batch:
            s, a, r, ns, d, lp = self.buffer[idx]
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)
            log_probs.append(lp)
        return (
            np.array(states), np.array(actions), np.array(rewards),
            np.array(next_states), np.array(dones), np.array(log_probs)
        )

    def clear(self):
        self.buffer = []
        self.size = 0

    def __len__(self):
        return len(self.buffer)
