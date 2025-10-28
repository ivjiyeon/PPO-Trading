from DownloadData import DataDownloader
from TechnicalIndicators import TechnicalIndicators
from PreprocessData import DataPreprocessor
from TradingEnvironment import TradingEnv
from ReplayBuffer import ReplayBuffer
from PPO import PPO
from VisualizeData import Visualize
from datetime import datetime
import numpy as np
import logging

    
def train(env, buffer, ppo, batch_size, checkpoint_freq, viz, n_episodes, epochs):
    logger.info("Starting training")
    # Track metrics for visualization
    episode_rewards = []
    episode_balances = []
    episode_actor_losses = []
    episode_critic_losses = []
    price_action_logs = []

    try:
        # Training loop
        for episode in range(n_episodes):
            state = env.reset()
            rewards = []
            balances=[]
            actor_losses = []
            critic_losses = []
            done = False
            buffer.clear()
            price_action_logs.clear()
            action_counts = {0: 0, 1: 0, 2: 0}

            while not done:
                action, log_prob = ppo.select_action(state)
                next_state, reward, done, info = env.step(action)
                buffer.add(state, action, reward, next_state, done, log_prob)
                state = next_state
                rewards.append(reward)
                balances.append(info['balance'])
                price_action_logs.append({
                    'time_step': env.current_step,
                    'close_price': info['close_price'],
                    'action': action
                })
                action_counts[action] += 1

                if len(buffer) >= batch_size:
                    logger.info(f"Episode {episode+1}, Step {env.current_step}: Buffer size={len(buffer)}, triggering PPO update")
                    # logger.info(f"Position: {info['position']} Action: {info['action']}")
                    ppo.logger.info(
                        f"---------------------------------- Episode {episode+1} ----------------------------------"
                    )
                    actor_loss, critic_loss = ppo.update(buffer, batch_size, epochs)
                    ppo.logger.info(f"---------------------------------------------------------------------------------")
                    actor_losses.append(actor_loss)
                    critic_losses.append(critic_loss)
                    buffer.clear()
                # else:
                    # logger.info(f"Episode {episode+1}, Step {step_count}: Buffer size={len(buffer)}")
                    # logger.info(f"Position: {info['position']} Action: {info['action']}")

            # rewards = np.array(rewards)
            rewards_mean = np.mean(rewards)
            balances_mean = np.mean(balances)
            actor_mean = np.mean(actor_losses)
            critic_mean = np.mean(critic_losses)
            logger.info(
                f"-------------------------------- Episode Summary --------------------------------\n"
                f"\t\t\t\t Episode {episode+1}/{n_episodes}: \n"
                f"\t\t\t\t Steps={env.current_step}, Reward={np.sum(rewards):.2f}, Balance={balances_mean:.2f}, \n"
                f"\t\t\t\t Actor Loss={actor_mean:.4f}, Critic Loss={critic_mean:.4f}\n"
                f"\t\t\t\t Actions={action_counts}, Reward Mean={rewards_mean:.4f}, Reward Std={np.std(rewards):.4f}\n"
                f"\t\t\t\t Win Trades={env.win_trades}, Total Trades={env.num_trades}, Win Rate={env.win_trades/env.num_trades:.4f}\n"
                f"\t\t\t\t ---------------------------------------------------------------------------------"
            )

            episode_rewards.append(rewards_mean)
            episode_balances.append(balances_mean)
            episode_actor_losses.append(actor_mean)
            episode_critic_losses.append(critic_mean)

            # Step the learning rate scheduler
            ppo.step_scheduler(rewards_mean)
            
            if (episode + 1) % checkpoint_freq == 0:
                ppo.save_checkpoints()
                logger.info(f"Checkpoint saved at episode {episode+1}")

        # Visualize training metrics
        episodes = list(range(1, n_episodes + 1))
        viz.plot_episode_rewards(episodes, episode_rewards)
        viz.plot_episode_balance(episodes, episode_balances)
        viz.plot_episode_losses(episodes, episode_actor_losses, episode_critic_losses)
        viz.plot_price_action(price_action_logs, title="Training Price and Actions")

        logger.info("Training completed successfully")
        return episode_rewards, episode_balances, episode_actor_losses, episode_critic_losses

    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        raise

def validate(ppo, valid_data, viz):
    # Evaluation on validation set
    env = TradingEnv(valid_data)
    state = env.reset()
    episode_reward = 0
    episode_balance = env.balance
    price_action_logs = []
    done = False
    while not done:
        action, _ = ppo.select_action(state)
        state, reward, done, info = env.step(action)
        episode_reward += reward
        episode_balance = info['balance']
        price_action_logs.append({
            'time_step': env.current_step,
            'close_price': info['close_price'],
            'action': action
        })
    logger.info(f"Validation Evaluation: Reward={episode_reward:.2f}, Final Balance={episode_balance:.2f}")
    viz.plot_price_action(price_action_logs, title="Validation Price and Actions")

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,  # Set to DEBUG for detailed logging
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log', mode='a'),  # Append mode
            logging.StreamHandler()
        ],
        force=True  # Reset handlers in Jupyter
    )
    logger = logging.getLogger(__name__)
    logger.info("Starting main execution")

    # Download data
    downloader = DataDownloader(
        symbol="BTC_USDT", 
        settle="usdt", 
        interval="1h", 
        output_file="btc_usdt_1h_data.csv"
    )
    start_date = "2019-11-17"
    end_date = datetime.now().strftime("%Y-%m-%d")
    # existing_file = "existing_btc_usdt_1h_data.csv"
    raw_data = downloader.run(start_date, end_date)

    # Add Indicators
    data = TechnicalIndicators(raw_data).add_indicators()

    # Preprocess data
    seq_length = 60
    train_fraction = 0.8
    scaler_type='standard'
    log_transform_cols = ['volume']

    preprocessor = DataPreprocessor(data)
    train_data, valid_data, test_data = preprocessor.prepare_for_rl_training(
        seq_length=seq_length, train_fraction=train_fraction, scaler_type=scaler_type,
        log_transform_cols=log_transform_cols
    )
    logger.info(f"Data preprocessed: Train={len(train_data['X'])}, Valid={len(valid_data['X'])}, Test={len(test_data['X'])}")

    # Initialize visualization
    viz = Visualize(train_data)
    viz.feature_distributions(normalized=False)
    viz.feature_distributions(normalized=True)
    viz.correlation_heatmap()

    # Initialize environment, buffer, and PPO
    env = TradingEnv(train_data)
    buffer = ReplayBuffer(capacity=10000) #, state_shape=(seq_length, len(train_data['feature_cols'])))
    ppo = PPO(
        feature_dim=len(train_data['feature_cols']),
        seq_len=seq_length,
        action_dim=3,
        hidden_dim=256,
        lr=3e-4,
        gamma=0.99,
        clip_epsilon=0.2,
        num_heads=2,
        dropout=0.1
    )

    batch_size=10
    checkpoint_freq=10
    n_episodes=100
    epochs=10
    train(env, buffer, ppo, batch_size, checkpoint_freq, viz, n_episodes, epochs)
    viz_val = Visualize(valid_data)
    validate(ppo, valid_data, viz)


# if __name__ == "__main__":
#     env = TradingEnv(input_data, trading_fee=0.001)
#     replay_buffer = ReplayBuffer(capacity=10000)  # Smaller for on-policy
#     ppo = PPO(feature_dim=25, seq_len=60, action_dim=3, num_heads=4, dropout=0.1)
#     num_episodes = 100
#     batch_size = 256

#     actor_losses, critic_losses = []
#     for episode in range(num_episodes):
#         state = env.reset()  # Shape: (60, 25)
#         episode_reward = 0
#         done = False
#         trajectory = []
#         while not done:
#             action, log_prob = ppo.select_action(state)  # State: (1, 60, 25)
#             next_state, reward, done, info = env.step(action)
#             trajectory.append((state, action, reward, next_state, done, log_prob))
#             state = next_state
#             episode_reward += reward
#         # Store trajectory in buffer
#         for state, action, reward, next_state, done, log_prob in trajectory:
#             replay_buffer.add(state, action, reward, next_state, done, log_prob)
#         # Update after collecting trajectory
#         if len(replay_buffer) >= batch_size:
#             actor_loss, critic_loss = ppo.update(replay_buffer, batch_size)
#             actor_losses.append(actor_loss)
#             critic_losses.append(critic_loss)
#         print(f"Episode {episode}, Reward: {episode_reward}, Balance: {info['balance']}")

