import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import logging

class Actor(nn.Module):
    def __init__(self, feature_dim, hidden_dim, action_dim, num_heads=2, dropout=0.1, chkpt_path="/content/drive/MyDrive/Colab Notebooks/weights/", name="actor.pt"):
        super(Actor, self).__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, action_dim)  # action_dim=3 for buy, sell, hold

        self.checkpoint_path = chkpt_path  + name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        batch_size, seq_len, _ = state.size()
        lstm_out, _ = self.lstm(state)  # Shape: (batch_size, seq_len, hidden_dim)
        
        x, _ = self.attention(lstm_out, lstm_out, lstm_out)  # batch_first=True, no transpose needed
        
        x = self.norm1(x)
        x = x + self.ffn(x)
        x = self.norm2(x)
        
        x = x[:, -1, :]  # Take last time step
        x = F.relu(self.fc1(x))
        logits = self.out(x)
        return logits

    def sample(self, state):
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, dist
    
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_path)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_path))

class Critic(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_heads=2, dropout=0.1, chkpt_path="/content/drive/MyDrive/Colab Notebooks/weights/", name="critic.pt"):
        super(Critic, self).__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

        self.checkpoint_path = chkpt_path + name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        batch_size, seq_len, _ = state.size()
        lstm_out, _ = self.lstm(state)  # Shape: (batch_size, seq_len, hidden_dim)
        
        x, _ = self.attention(lstm_out, lstm_out, lstm_out)  # batch_first=True, no transpose needed
        
        x = self.norm1(x)
        x = x + self.ffn(x)
        x = self.norm2(x)
        
        x = x[:, -1, :]  # Take last time step
        x = F.relu(self.fc1(x))
        return self.out(x)
    
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_path)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_path))

class PPO:
    def __init__(self, feature_dim=26, seq_len=60, action_dim=3, hidden_dim=256, lr=3e-4, gamma=0.99, clip_epsilon=0.2, num_heads=2, dropout=0.1, file_name=""):
        self.actor = Actor(feature_dim, hidden_dim, action_dim, num_heads, dropout, name=file_name + "actor.pt")
        self.critic = Critic(feature_dim, hidden_dim, num_heads, dropout, name=file_name + "critic.pt")
        
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=0.01)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), lr=lr, weight_decay=0.01)
        
        # Learning rate schedulers
        self.actor_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.actor_optimizer, mode='max', factor=0.5, patience=10, verbose=True
        )
        self.critic_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.critic_optimizer, mode='max', factor=0.5, patience=10, verbose=True
        )

        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.actor.to(self.device)
        self.critic.to(self.device)

        # Configure logger for PPO
        self.logger = logging.getLogger('PPO')
        self.logger.setLevel(logging.INFO)  # Set to INFO for detailed logging
        handlers = [
            logging.FileHandler('/content/drive/MyDrive/Colab Notebooks/ppo_training.log', mode='a'),  # Append mode
            logging.StreamHandler()
        ]
        for handler in handlers:
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            handler.setLevel(logging.INFO)
        self.logger.handlers = handlers  # Replace handlers to avoid conflicts
        self.logger.propagate = False  # Prevent propagation to root logger
        self.logger.info(f"PPO initialized: feature_dim={feature_dim}, seq_len={seq_len}, action_dim={action_dim}")

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # Add batch dim: (1, 60, 25)
        action, log_prob, _ = self.actor.sample(state)
        return action.cpu().item(), log_prob.cpu().item()

    # def compute_advantages(self, rewards, values, next_value, dones):
    #     advantages = []
    #     gae = 0
    #     for r, v, nv, d in zip(reversed(rewards), reversed(values), reversed(next_value), reversed(dones)):
    #         delta = r + self.gamma * nv * (1 - d) - v
    #         gae = delta + self.gamma * 0.95 * (1 - d) * gae  # GAE with lambda=0.95
    #         advantages.insert(0, gae)
    #         nv = v
    #     return torch.tensor(advantages, dtype=torch.float32).to(self.device)

    def compute_advantages(self, rewards, values, next_values, dones):
        advantages = np.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_values[t] * (1 - dones[t]) - values[t]
            advantages[t] = delta + self.gamma * 0.95 * (1 - dones[t]) * last_gae
            last_gae = advantages[t]
        return advantages

    def update(self, replay_buffer, batch_size, epochs=10):
        """
        Update actor and critic networks using PPO.
        
        Args:
            replay_buffer (ReplayBuffer): Buffer containing experiences.
            batch_size (int): Number of experiences to sample.
            epochs (int): Number of training epochs.
        
        Returns:
            tuple: (actor_mean_loss, critic_mean_loss)
        """
        self.logger.info(f"Starting PPO update: batch_size={batch_size}, epochs={epochs}")
        states, actions, rewards, next_states, dones, old_log_probs = replay_buffer.sample(batch_size)
        
        # Validate shapes
        self.logger.info(f"Sampled batch: states.shape={states.shape}, actions.shape={actions.shape}")
        if states.shape[1:] != (60, 26) or next_states.shape[1:] != (60, 26):
            raise ValueError(f"States and next_states must have shape (batch_size, 60, 25), got {states.shape}, {next_states.shape}")
        if actions.shape != (batch_size,) or rewards.shape != (batch_size,) or dones.shape != (batch_size,) or old_log_probs.shape != (batch_size,):
            raise ValueError(f"Actions, rewards, dones, and old_log_probs must have shape (batch_size,), got {actions.shape}, {rewards.shape}, {dones.shape}, {old_log_probs.shape}")

        states = torch.FloatTensor(states).to(self.device)  # Shape: (batch_size, 60, 25)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        
        # Compute initial values and next_values with no_grad to detach from graph
        with torch.no_grad():
            values = self.critic(states).squeeze()
            next_values = self.critic(next_states).squeeze()
        
        advantages = self.compute_advantages(rewards.cpu().numpy(), values.cpu().numpy(), next_values.cpu().numpy(), dones.cpu().numpy())
        # Clip advantages to prevent numerical issues
        advantages = np.clip(advantages, -10, 10)
        self.logger.info(f"Advantages: mean={np.mean(advantages):.4f}, std={np.std(advantages):.4f}, min={np.min(advantages):.4f}, max={np.max(advantages):.4f}")
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = advantages + values
        
        actor_mean_loss = []
        critic_mean_loss = []
        for epoch in range(epochs):
            # self.logger.info(f"Update epoch {epoch+1}/{epochs}")
            # Actor update
            _, log_probs, dist = self.actor.sample(states)
            
            ratio = torch.clamp(torch.exp(log_probs - old_log_probs), 0.0, 10.0)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * dist.entropy().mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            self.actor_optimizer.step()
            actor_mean_loss.append(actor_loss.item())
            
            # Critic update
            values = self.critic(states).squeeze()
            critic_loss = F.mse_loss(values, returns)
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
            self.critic_optimizer.step()
            critic_mean_loss.append(critic_loss.item())
            
            # Log metrics for this epoch
            # self.logger.info(
            #     f"Update Epoch {epoch+1}/{epochs}: "
            #     f"Actor Loss={actor_loss.item():.4f}, Critic Loss={critic_loss.item():.4f}, "
            #     f"Entropy={dist.entropy().mean().item():.4f}"
            # )
            
            # Force flush the FileHandler
            # for handler in self.logger.handlers:
            #     if isinstance(handler, logging.FileHandler):
            #         handler.flush()

        actor_mean = np.mean(actor_mean_loss)
        critic_mean = np.mean(critic_mean_loss)
        # self.logger.info(f"PPO update completed: actor_max_loss={actor_max_loss:.4f}, critic_max_loss={critic_max_loss:.4f}")
        self.logger.info(f"PPO update completed: actor_mean_loss={actor_mean:.4f}, critic_mean_loss={critic_mean:.4f}, "
                         f"actor_lr={self.actor_optimizer.param_groups[0]['lr']:.6f}, "
                         f"critic_lr={self.critic_optimizer.param_groups[0]['lr']:.6f}")
        return actor_mean, critic_mean
    
    def step_scheduler(self, metric):
        """
        Step the learning rate schedulers based on a metric (e.g., episode reward).
        """
        self.actor_scheduler.step(metric)
        self.critic_scheduler.step(metric)

    def save_checkpoints(self):
        self.actor.save_checkpoint()
        self.critic.save_checkpoint()

    def load_checkpoints(self):
        self.actor.load_checkpoint()
        self.critic.load_checkpoint()