import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
from plotly.subplots import make_subplots
# import mplfinance as mpf
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

class Visualize:
    """
    A class to visualize processed BTC 1h trading data with 25 features for RL training.
    Assumes input is the output of DataPreprocessor: rl_data with 'X' (sequences), 
    'original_df' (raw features), 'feature_cols', 'scalers_list'.
    """
    
    def __init__(self, rl_data):
        """
        Initialize with processed data from DataPreprocessor.
        
        Args:
            rl_data (dict): Contains 'X' (sequences), 'original_df' (raw features), 
                           'feature_cols' (list of feature names), 'scalers_list' (list of scalers).
        """
        self.rl_data = rl_data
        self.original_df = rl_data['original_df']
        self.X = rl_data['X']  # Shape: (n_sequences, 60, 25)
        self.feature_cols = rl_data['feature_cols']
        self.scalers_list = rl_data['scalers_list']
    
    # def time_series_plot(self, key_features=None):
    #     """
    #     Plot time-series of key features using Plotly for interactivity.
        
    #     Args:
    #         key_features (list, optional): Features to plot (default: close, volume, rsi_14, cmf_20, Ichimoku).
    #     """
    #     if key_features is None:
    #         key_features = ['close', 'volume', 'rsi_14', 'cmf_20', 'tenkan_sen', 'kijun_sen',
    #                         'senkou_span_a', 'senkou_span_b']
        
    #     fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
    #                         subplot_titles=('Price and Ichimoku Cloud', 'Volume', 'RSI and CMF'),
    #                         vertical_spacing=0.1)
        
    #     # Price and Ichimoku Cloud
    #     for feature in ['close', 'tenkan_sen', 'kijun_sen']:
    #         if feature in self.original_df.columns:
    #             fig.add_trace(go.Scatter(x=self.original_df.index, y=self.original_df[feature],
    #                                     name=feature.title()), row=1, col=1)
    #     if 'senkou_span_a' in self.original_df.columns:
    #         fig.add_trace(go.Scatter(x=self.original_df.index, y=self.original_df['senkou_span_a'],
    #                                 name='Senkou Span A', line=dict(color='orange'), fill='tonexty',
    #                                 fillcolor='rgba(255,165,0,0.2)'), row=1, col=1)
    #     if 'senkou_span_b' in self.original_df.columns:
    #         fig.add_trace(go.Scatter(x=self.original_df.index, y=self.original_df['senkou_span_b'],
    #                                 name='Senkou Span B', line=dict(color='purple'), fill='tonexty',
    #                                 fillcolor='rgba(128,0,128,0.2)'), row=1, col=1)
        
    #     # Volume
    #     if 'volume' in self.original_df.columns:
    #         fig.add_trace(go.Bar(x=self.original_df.index, y=self.original_df['volume'], name='Volume'),
    #                      row=2, col=1)
        
    #     # RSI and CMF
    #     for feature in ['rsi_14', 'cmf_20']:
    #         if feature in self.original_df.columns:
    #             fig.add_trace(go.Scatter(x=self.original_df.index, y=self.original_df[feature],
    #                                     name=feature.title()), row=3, col=1)
        
    #     fig.update_layout(title='BTC 1h Data with Ichimoku Cloud, Volume, RSI, and CMF',
    #                      xaxis3_title='Timestamp', height=800, showlegend=True)
    #     fig.show()
    
    def feature_distributions(self, key_features=None, normalized=False):
        """
        Plot histograms of feature distributions (raw or normalized).
        
        Args:
            key_features (list, optional): Features to plot (default: close, volume, obv, rsi_14, cmf_20, tenkan_sen).
            normalized (bool): If True, plot normalized sequence data; else, raw data.
        """
        if key_features is None:
            key_features = ['close', 'atr_14', 'rsi_14', 'cmf_20', 'ichimoku_a', 'obv', 'vwap']
        
        # Dynamically calculate subplot grid
        n_features = len(key_features)
        ncols = 2
        nrows = (n_features + 1) // 2  # Ceiling division
        plt.figure(figsize=(15, 5 * nrows))
        
        for i, feature in enumerate(key_features, 1):
            plt.subplot(nrows, ncols, i)
            if normalized:
                idx = self.feature_cols.index(feature)
                data = self.X[:, -1, idx].flatten()  # Last time step
                title = f'Normalized {feature}'
            else:
                data = self.original_df[feature]
                title = f'Raw {feature}'
            sns.histplot(data, bins=50, kde=True)
            plt.title(title)
            plt.xlabel(feature)
            plt.ylabel('Count')
        plt.tight_layout()
        plt.show()
    
    def correlation_heatmap(self, key_features=None):
        """
        Plot correlation heatmap of features.
        
        Args:
            key_features (list, optional): Features to include (default: close, volume, rsi_14, cmf_20, Ichimoku).
        """
        if key_features is None:
            key_features = ['close', 'atr_14', 'rsi_14', 'cmf_20', 'ichimoku_a', 'obv', 'vwap']
        
        corr_matrix = self.original_df[key_features].corr()
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Correlation Heatmap of Key Features')
        plt.show()
    
    # def candlestick_with_indicators(self, start_idx=0, end_idx=500):
    #     """
    #     Plot candlestick chart with overlaid indicators (Ichimoku Cloud, MACD).
        
    #     Args:
    #         start_idx (int): Start index for plotting.
    #         end_idx (int): End index for plotting.
    #     """
    #     df_plot = self.original_df[['open', 'high', 'low', 'close', 'volume']].copy()
    #     df_plot = df_plot.iloc[start_idx:end_idx]
    #     df_plot.index = pd.to_datetime(df_plot.index)
        
    #     # Add indicators
    #     add_plots = [
    #         mpf.make_addplot(self.original_df['tenkan_sen'].iloc[start_idx:end_idx], color='red', label='Tenkan-sen'),
    #         mpf.make_addplot(self.original_df['kijun_sen'].iloc[start_idx:end_idx], color='green', label='Kijun-sen'),
    #         mpf.make_addplot(self.original_df['senkou_span_a'].iloc[start_idx:end_idx], color='orange', alpha=0.3,
    #                          fill_between=dict(y2=self.original_df['senkou_span_b'].iloc[start_idx:end_idx])),
    #         mpf.make_addplot(self.original_df['senkou_span_b'].iloc[start_idx:end_idx], color='purple', alpha=0.3),
    #         mpf.make_addplot(self.original_df['macd'].iloc[start_idx:end_idx], panel=1, color='blue', label='MACD'),
    #         mpf.make_addplot(self.original_df['macd_signal'].iloc[start_idx:end_idx], panel=1, color='orange', label='MACD Signal')
    #     ]
        
    #     mpf.plot(df_plot, type='candle', volume=True, addplot=add_plots,
    #              title='BTC 1h Candlestick with Ichimoku Cloud and MACD',
    #              style='yahoo', figsize=(14, 8))
    
    def sequence_visualization(self, sequence_idx=0, key_features=None):
        """
        Visualize a single sequence (normalized) for RL state inspection.
        
        Args:
            sequence_idx (int): Index of the sequence to plot.
            key_features (list, optional): Features to plot (default: close, volume, rsi_14, cmf_20, tenkan_sen).
        """
        if key_features is None:
            key_features = ['close', 'volume', 'rsi_14', 'cmf_20', 'tenkan_sen']
        
        sample_sequence = self.X[sequence_idx]  # Shape: (60, 25)
        plt.figure(figsize=(14, 8))
        for feature in key_features:
            idx = self.feature_cols.index(feature)
            plt.plot(range(60), sample_sequence[:, idx], label=feature)
        plt.title(f'Sample Sequence (Index {sequence_idx})')
        plt.xlabel('Time Step')
        plt.ylabel('Normalized Value')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def pca_visualization(self, n_samples=1000, action_labels=None):
        """
        Visualize sequences in 2D using PCA, optionally with action labels.
        
        Args:
            n_samples (int): Number of sequences to visualize (to manage computation).
            action_labels (list, optional): Labels for sequences (e.g., buy/sell/hold).
        """
        # Subsample sequences
        n_samples = min(n_samples, self.X.shape[0])
        indices = np.random.choice(self.X.shape[0], n_samples, replace=False)
        X_subset = self.X[indices]  # Shape: (n_samples, 60, 25)
        X_flat = X_subset.reshape(n_samples, -1)  # Shape: (n_samples, 60*25)
        
        # Apply PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_flat)
        explained_variance = pca.explained_variance_ratio_
        print(f"PCA Explained Variance Ratio: {explained_variance}")
        
        # Plot
        plt.figure(figsize=(10, 8))
        if action_labels is None:
            plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5)
        else:
            labels = np.array(action_labels)[indices]
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=label, alpha=0.5)
            plt.legend()
        plt.title('PCA Visualization of Sequences')
        plt.xlabel(f'PC1 ({explained_variance[0]:.2%} Variance)')
        plt.ylabel(f'PC2 ({explained_variance[1]:.2%} Variance)')
        plt.show()
        
        # Optional: Plot feature contributions to PC1
        loadings = pca.components_[0]  # Shape: (60*25,)
        feature_names = [f"{col}_t{i}" for col in self.feature_cols for i in range(60)]
        top_features = np.argsort(np.abs(loadings))[-5:]
        plt.figure(figsize=(10, 5))
        plt.bar([feature_names[i] for i in top_features], loadings[top_features])
        plt.title('Top 5 Feature Contributions to PC1')
        plt.xticks(rotation=45)
        plt.show()
    
    def umap_visualization(self, n_samples=1000, n_neighbors=15, action_labels=None):
        """
        Visualize sequences in 2D using UMAP, optionally with action labels.
        
        Args:
            n_samples (int): Number of sequences to visualize (to manage computation).
            n_neighbors (int): UMAP parameter controlling local vs. global structure.
            action_labels (list, optional): Labels for sequences (e.g., buy/sell/hold).
        """
        # Subsample sequences
        n_samples = min(n_samples, self.X.shape[0])
        indices = np.random.choice(self.X.shape[0], n_samples, replace=False)
        X_subset = self.X[indices]  # Shape: (n_samples, 60, 25)
        X_flat = X_subset.reshape(n_samples, -1)  # Shape: (n_samples, 60*25)
        
        # Apply UMAP
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=42)
        X_umap = reducer.fit_transform(X_flat)
        
        # Plot
        plt.figure(figsize=(10, 8))
        if action_labels is None:
            plt.scatter(X_umap[:, 0], X_umap[:, 1], alpha=0.5)
        else:
            labels = np.array(action_labels)[indices]
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                plt.scatter(X_umap[mask, 0], X_umap[mask, 1], label=label, alpha=0.5)
            plt.legend()
        plt.title('UMAP Visualization of Sequences')
        plt.xlabel('UMAP Component 1')
        plt.ylabel('UMAP Component 2')
        plt.show()
    
    def tsne_visualization(self, n_samples=1000, perplexity=30, action_labels=None):
        """
        Visualize sequences in 2D using t-SNE, optionally with action labels.
        
        Args:
            n_samples (int): Number of sequences to visualize (to manage computation).
            perplexity (float): t-SNE perplexity parameter.
            action_labels (list, optional): Labels for sequences (e.g., buy/sell/hold).
        """
        # Subsample sequences
        n_samples = min(n_samples, self.X.shape[0])
        indices = np.random.choice(self.X.shape[0], n_samples, replace=False)
        X_subset = self.X[indices]  # Shape: (n_samples, 60, 25)
        X_flat = X_subset.reshape(n_samples, -1)  # Shape: (n_samples, 60*25)
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        X_tsne = tsne.fit_transform(X_flat)
        
        # Plot
        plt.figure(figsize=(10, 8))
        if action_labels is None:
            plt.scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.5)
        else:
            labels = np.array(action_labels)[indices]
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], label=label, alpha=0.5)
            plt.legend()
        plt.title('t-SNE Visualization of Sequences')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.show()

    @staticmethod
    def plot_episode_rewards(x, y):
        # Plot episode rewards
        plt.figure(figsize=(10, 5))
        plt.plot(x, y, label='Episode Reward', color='#4CAF50')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_episode_balance(x, y):
        # Plot balance
        plt.figure(figsize=(10, 5))
        plt.plot(x, y, label='Account Balance', color='#2196F3')
        plt.xlabel('Episode')
        plt.ylabel('Balance ($)')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_episode_losses(x, y_actor, y_critic):
        # Plot losses
        plt.figure(figsize=(10, 5))
        plt.plot(x, y_actor, label='Actor Loss', color='#FF5722')
        plt.plot(x, y_critic, label='Critic Loss', color='#9C27B0')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.title('Actor and Critic Losses Over Training')
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_price_action(price_action_logs, title="BTC Price and Trading Actions"):
        # Convert to DataFrame
        df = pd.DataFrame(price_action_logs)
        # Plot price and actions
        plt.figure(figsize=(10, 5))
        plt.plot(df['time_step'], df['close_price'], label='BTC Close Price', color='#2196F3')
        buy_actions = df[df['action'] == 0]
        sell_actions = df[df['action'] == 1]
        plt.scatter(buy_actions['time_step'], buy_actions['close_price'], label='Buy', color='#4CAF50', marker='^', s=100)
        plt.scatter(sell_actions['time_step'], sell_actions['close_price'], label='Sell', color='#FF5722', marker='v', s=100)
        plt.xlabel('Time Step')
        plt.ylabel('Price ($)')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.show()

# Example usage:
if __name__ == "__main__":
    # Assume rl_data is from DataPreprocessor
    # Example: rl_data = preprocessor.prepare_for_rl_training(...)
    
    # Initialize Visualize class
    viz = Visualize(rl_data)
    
    # Time-series plot
    # viz.time_series_plot()
    
    # Feature distributions (raw and normalized)
    viz.feature_distributions(normalized=False)
    viz.feature_distributions(normalized=True)
    
    # Correlation heatmap
    viz.correlation_heatmap()
    
    # Candlestick chart
    # viz.candlestick_with_indicators(start_idx=0, end_idx=500)
    
    # Sequence visualization
    viz.sequence_visualization(sequence_idx=0)
    
    # Dimensionality reduction visualizations
    action_labels = ['buy' if i % 3 == 0 else 'sell' if i % 3 == 1 else 'hold' for i in range(rl_data['X'].shape[0])]
    viz.pca_visualization(n_samples=1000, action_labels=action_labels)
    viz.umap_visualization(n_samples=1000, n_neighbors=15, action_labels=action_labels)
    viz.tsne_visualization(n_samples=1000, perplexity=30, action_labels=action_labels)
