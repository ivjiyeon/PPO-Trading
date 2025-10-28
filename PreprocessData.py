import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class DataPreprocessor:
    """
    A class to preprocess a DataFrame (with or without indicators) for RL training
    by normalizing sequences to avoid look-ahead bias. The states are sequences of all features,
    including 'close', for the model to choose actions (buy/sell/hold). Rewards are computed
    externally using original closing prices.
    
    Assumes input DataFrame has a timestamp index and numeric columns.
    """
    
    def __init__(self, data):
        """
        Initialize with a DataFrame (raw or with indicators).
        
        Args:
            data (pd.DataFrame): DataFrame with timestamp index and numeric columns.
        """
        self.data = data.copy()
        self.feature_cols = [col for col in data.columns if col != 'timestamp']
        
    def normalize_sequence(self, sequence, scaler_type='standard', log_transform_cols=None):
        """
        Normalize a single sequence using only its data to avoid look-ahead bias.
        
        Args:
            sequence (np.array): Sequence of shape (seq_length, n_features).
            feature_cols (list): List of feature column names.
            scaler_type (str): 'minmax', 'standard', or 'robust'.
            log_transform_cols (list, optional): Indices of columns for log transformation.
            
        Returns:
            tuple: (scaled_sequence, scalers)
        """
        # Apply log transformation to specified columns
        scalers = {'log_transformed': log_transform_cols or [], 'feature_cols': self.feature_cols}
        if log_transform_cols:
            for col_name in log_transform_cols:
                if col_name not in self.feature_cols:
                    raise ValueError(f"Column {col_name} not in feature_cols")
                col_idx = self.feature_cols.index(col_name)
                # Clip negative values to zero for log1p
                sequence[:, col_idx] = np.log1p(np.clip(sequence[:, col_idx], 0, None))
        
        # Initialize scaler
        if scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError("scaler_type must be 'minmax', 'standard', or 'robust'")
        
        # Normalize sequence
        scaled_sequence = scaler.fit_transform(sequence)
        scalers['feature_scaler'] = scaler
        
        return scaled_sequence, scalers
    
    def inverse_normalize(self, scaled_sequence, scalers):
        scaled_sequence = scalers['feature_scaler'].inverse_transform(scaled_sequence)
        if scalers['log_transformed']:
            for col_idx in scalers['log_transformed']:
                scaled_sequence[:, col_idx] = np.expm1(scaled_sequence[:, col_idx])
        return scaled_sequence

    def create_sequences(self, features, seq_length=60, scaler_type='standard', log_transform_cols=None):
        """
        Create time-series sequences with rolling normalization to avoid look-ahead bias.
        No target; sequences serve as states for RL actions.
        
        Args:
            features (np.array): Features of shape (n_samples, n_features).
            feature_cols (list): List of feature column names.
            seq_length (int): Length of input sequence.
            scaler_type (str): 'minmax', 'standard', or 'robust'.
            log_transform_cols (list, optional): Column names for log transformation.
            
        Returns:
            tuple: (X: np.array (n_seq, seq_length, n_features), scalers: list)
        """
        # Convert log_transform_cols to column indices
        # log_indices = (
        #     [self.feature_cols.index(col) for col in log_transform_cols if col in self.feature_cols]
        #     if log_transform_cols else None
        # )
        # print(f"log indices {log_indices}")
        X, scalers_list = [], []
        for i in range(seq_length, len(features)):
            # Extract sequence
            sequence = features[i-seq_length:i]
            
            # Normalize sequence
            scaled_sequence, scalers = self.normalize_sequence(
                sequence, scaler_type, log_transform_cols
            )
            
            X.append(scaled_sequence)
            scalers_list.append(scalers)
        
        return np.array(X), scalers_list
    
    def prepare_for_rl_training(self, seq_length=60, train_fraction=0.8, scaler_type='standard', log_transform_cols=None):
        """
        Full preprocessing pipeline for RL: create normalized sequences as states.
        Includes all features (OHLCV + indicators) in states; rewards computed externally
        using original closing prices and actions (buy/sell/hold).
        
        Args:
            seq_length (int): Sequence length for transformer state.
            scaler_type (str): Scaling method ('minmax', 'standard', or 'robust').
            log_transform_cols (list, optional): Columns for log transformation (e.g., ['volume', 'volume_4h']).
            
        Returns:
            dict: Contains 'X' (states), 'scalers_list', 'feature_cols', 'original_df'.
        """
        # Include all columns as features (including 'close' for state)
        features = self.data[self.feature_cols].values
        
        # Create sequences
        X, scalers_list = self.create_sequences(
            features, seq_length, scaler_type, log_transform_cols
        )
        
        train_size = int(train_fraction * len(X))
        valid_size = train_size + int((1 - train_fraction) * 0.75 * len(X))
        train_data = {
            'X': X[:train_size],
            'original_df': self.data.iloc[:train_size + seq_length - 1].copy(),  # Include lookback for sequences
            'feature_cols': self.feature_cols,
            'scalers_list': scalers_list[:train_size]
        }
        valid_data = {
            'X': X[train_size:valid_size],
            'original_df': self.data.iloc[train_size:valid_size + seq_length - 1].copy(),  # Start after train sequences
            'feature_cols': self.feature_cols,
            'scalers_list': scalers_list[train_size:valid_size]
        }
        test_data = {
            'X': X[valid_size:],
            'original_df': self.data.iloc[valid_size:].copy(),  # Start after train sequences
            'feature_cols': self.feature_cols,
            'scalers_list': scalers_list[valid_size:]
        }
        return train_data, valid_data, test_data, (0, train_size, valid_size)
        
        ''' {
            'X': X,  # Shape: (n_sequences, seq_length, n_features) - states for RL
            'scalers_list': scalers_list,  # List of scalers for each sequence
            'feature_cols': feature_cols,
            'original_df': self.data  # For computing rewards using original closes
        }'''