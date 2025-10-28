import numpy as np
import gym
from gym import spaces

class TradingEnv(gym.Env):
    """
    Trading environment for BTC 1h data with 26 features, supporting long and short positions.
    States: (60, 26). Actions: 0 (buy), 1 (sell), 2 (hold).
    Reward: Percentage gain/loss after fees on position exit; 0 otherwise.
    """
    def __init__(self, input_data, trading_fee=0.001, max_episode_length=500, data_index=0, returns_window=20):
        super(TradingEnv, self).__init__()
        self.X = input_data['X']  # Shape: (n_sequences, 60, 25)
        self.X = np.concatenate([self.X, np.zeros((self.X.shape[0], 60, 1))], axis=2)
        self.original_df = input_data['original_df']
        self.scalers_list = input_data['scalers_list']
        self.feature_cols = input_data['feature_cols']
        self.close_idx = self.feature_cols.index('close')
        self.data_index = data_index
        self.n_sequences = len(self.X)
        self.trading_fee = trading_fee
        self.max_episode_length = max_episode_length
        self.balance = 10000
        self.cum_rewards = 0.0
        self.position = 0  # 'short': -1, 'none': 0, 'long': 1,
        self.entry_price = None
        self.win_rate = 0
        self.num_trades = 0
        self.current_step = 0
        self.max_steps = self.n_sequences - 1
        # self.returns_window = returns_window
        # self.returns_buffer = []  # List to store recent returns
        self.action_space = spaces.Discrete(3)  # 0: buy, 1: sell, 2: hold
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(60, len(self.feature_cols) + 1), dtype=np.float32
        )

    def reset(self):
        self.current_step = 0
        self.balance = 10000
        self.cum_rewards = 0.0
        self.position = 0
        self.entry_price = None
        # self.returns_buffer = []
        self.win_trades = 0
        self.num_trades = 0
        return self._get_state()

    def step(self, action):
        # Get current close price
        current_close = self.original_df.iloc[self.current_step + self.data_index + self.X.shape[1] - 1]['close']

        reward = 0.0
        pnl = 0.0

        if action == 0:  # Buy
            if self.position == -1: #'short':  # Exit short
                pnl = (self.entry_price - current_close) / self.entry_price - self.trading_fee
                self.position = 0 #'none
                self.entry_price = None
                self.num_trades += 1
                if pnl > 0:
                    self.win_trades += 1
            elif self.position == 0: #'none':  # Enter long                
                pnl = -self.trading_fee
                self.position = 1 #'long'
                self.entry_price = current_close
            reward = self._compute_rewards(pnl) 

        elif action == 1:  # Sell
            if self.position == 1: #'long':  # Exit long
                pnl = (current_close - self.entry_price) / self.entry_price - self.trading_fee
                reward = self._compute_rewards(pnl)
                self.position = 0 #'none'
                self.entry_price = None
                self.num_trades += 1
                if pnl > 0:
                    self.win_trades += 1
            elif self.position == 0: #'none':  # Enter short
                pnl = -self.trading_fee
                self.position = -1 #'short'
                self.entry_price = current_close
            reward = self._compute_rewards(pnl) 
        # Action 2: Hold, reward = 0

        if reward != 0:
            self.cum_rewards += reward
            self.balance = self.balance * (1 + pnl)
            # Update returns buffer for Sharpe
            # self.returns_buffer.append(pnl)
            # if len(self.returns_buffer) > self.returns_window:
            #     self.returns_buffer.pop(0)

        self.current_step += 1
        done = self.current_step >= self.max_steps or self.balance <= 0 or self.current_step >= self.max_episode_length

        next_state = self._get_state(done)
        info = {
            'close_price': current_close,
            'position': self.position,
            'action': action,
            'reward': reward,
            'cum_rewards': self.cum_rewards,
            'balance': self.balance,
            'pnl': pnl
        }
        return next_state, reward, done, info

    def _get_state(self, done=0):
        if done:
            return self.X[self.current_step - 1]
        if self.current_step != 0:
            self.X[self.current_step][:-1][-1] = self.X[self.current_step - 1][1:][-1]
        self.X[self.current_step][-1][-1] = self.position
        return self.X[self.current_step]

    def _compute_rewards(self, pnl):
        """Compute Sharpe ratio for risk-adjusted reward (risk-free rate=0)."""
        return (pnl + 0.25) / 0.5 * 2 - 1
        # if len(self.returns_buffer) == 0:
        #     return pnl  # No std yet, return raw pnl
        # mean_return = np.mean(self.returns_buffer)
        # std_return = np.std(self.returns_buffer) + 1e-6  # Avoid division by zero
        # return (pnl - mean_return) / std_return