import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class TradingBacktest:
    """
    Backtest the trading strategy with position management
    """
    def __init__(self, df, model, feature_cols, holding_period=5, threshold=0.6, max_positions=2):
        self.df = df.copy()
        self.model = model
        self.feature_cols = feature_cols
        self.holding_period = holding_period
        self.threshold = threshold
        self.max_positions = max_positions
        self.trades = []
        self.positions = []
        
    def run_backtest(self):
        """
        Execute the backtesting strategy
        """
        print("\n" + "="*60)
        print("RUNNING BACKTEST")
        print("="*60)
        
        for i in range(len(self.df)):
            current_date = self.df.iloc[i]['Date']
            
            # Close expired positions (5 days old)
            self.close_expired_positions(i, current_date)
            
            # Check if we can open new positions
            if len(self.positions) < self.max_positions:
                self.check_new_signals(i, current_date)
        
        # Close any remaining open positions at the end
        for pos in self.positions:
            self.close_position(pos, len(self.df) - 1, self.df.iloc[-1]['Date'], forced=True)
        
        return self.trades
    
    def check_new_signals(self, i, current_date):
        """
        Check for new trading signals
        """
        # Get features for current row
        X_current = self.df.iloc[i:i+1][self.feature_cols]
        
        # Get prediction probabilities
        proba = self.model.predict_proba(X_current)[0]
        
        # Class mapping: typically [class_-1, class_0, class_1]
        # Get indices of classes
        classes = self.model.classes_
        
        # Find probability for each class
        class_proba = dict(zip(classes, proba))
        
        # Check for long signal (positive class with high probability)
        if 1 in class_proba and class_proba[1] > self.threshold:
            self.open_position(i, current_date, 'long', class_proba[1])
        
        # Check for short signal (negative class with high probability)
        elif -1 in class_proba and class_proba[-1] > self.threshold:
            self.open_position(i, current_date, 'short', class_proba[-1])
    
    def open_position(self, i, date, direction, probability):
        """
        Open a new position
        """
        position = {
            'entry_idx': i,
            'entry_date': date,
            'entry_price': self.df.iloc[i]['eua'],
            'direction': direction,
            'probability': probability,
            'exit_idx': None,
            'exit_date': None,
            'exit_price': None
        }
        self.positions.append(position)
    
    def close_expired_positions(self, current_idx, current_date):
        """
        Close positions that have been open for 5 days
        """
        positions_to_close = []
        for pos in self.positions:
            if current_idx - pos['entry_idx'] >= self.holding_period:
                positions_to_close.append(pos)
        
        for pos in positions_to_close:
            self.close_position(pos, current_idx, current_date)
    
    def close_position(self, position, exit_idx, exit_date, forced=False):
        """
        Close a position and record the trade
        """
        position['exit_idx'] = exit_idx
        position['exit_date'] = exit_date
        position['exit_price'] = self.df.iloc[exit_idx]['eua']
        
        # Calculate return
        if position['direction'] == 'long':
            ret = ((position['exit_price'] - position['entry_price']) / position['entry_price']) * 100
        else:  # short
            ret = ((position['entry_price'] - position['exit_price']) / position['entry_price']) * 100
        
        position['return_pct'] = ret
        position['pnl'] = ret  # Assuming 100% allocation
        
        self.trades.append(position.copy())
        self.positions.remove(position)
    
    def calculate_performance(self):
        """
        Calculate detailed performance metrics
        """
        if not self.trades:
            print("No trades executed!")
            return None
        
        trades_df = pd.DataFrame(self.trades)
        trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
        trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])
        
        # Overall metrics
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['return_pct'] > 0])
        losing_trades = len(trades_df[trades_df['return_pct'] < 0])
        
        avg_return = trades_df['return_pct'].mean()
        max_return = trades_df['return_pct'].max()
        max_loss = trades_df['return_pct'].min()
        
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        # Monthly returns
        trades_df['year_month'] = trades_df['exit_date'].dt.to_period('M')
        monthly_returns = trades_df.groupby('year_month')['return_pct'].sum()
        
        # Annual returns
        trades_df['year'] = trades_df['exit_date'].dt.year
        annual_returns = trades_df.groupby('year')['return_pct'].sum()
        
        # Print results
        print("\n" + "="*60)
        print("BACKTEST RESULTS")
        print("="*60)
        print(f"\nTotal Trades: {total_trades}")
        print(f"Winning Trades: {winning_trades}")
        print(f"Losing Trades: {losing_trades}")
        print(f"Win Rate: {win_rate:.2f}%")
        print(f"\nAverage Return per Trade: {avg_return:.2f}%")
        print(f"Max Return per Trade: {max_return:.2f}%")
        print(f"Max Loss per Trade: {max_loss:.2f}%")
        
        print("\n" + "-"*60)
        print("ANNUAL RETURNS")
        print("-"*60)
        for year, ret in annual_returns.items():
            print(f"{year}: {ret:.2f}%")
        
        print("\n" + "-"*60)
        print("MONTHLY RETURNS (Last 12 months)")
        print("-"*60)
        for month, ret in monthly_returns.tail(12).items():
            print(f"{month}: {ret:.2f}%")
        
        return {
            'trades_df': trades_df,
            'monthly_returns': monthly_returns,
            'annual_returns': annual_returns,
            'metrics': {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'win_rate': win_rate,
                'avg_return': avg_return,
                'max_return': max_return,
                'max_loss': max_loss
            }
        }


def visualize_backtest_results(results):
    """
    Create comprehensive backtest visualizations
    """
    trades_df = results['trades_df']
    monthly_returns = results['monthly_returns']
    annual_returns = results['annual_returns']
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Cumulative Returns
    ax1 = fig.add_subplot(gs[0, :])
    trades_df_sorted = trades_df.sort_values('exit_date')
    cumulative_returns = trades_df_sorted['return_pct'].cumsum()
    ax1.plot(trades_df_sorted['exit_date'], cumulative_returns, linewidth=2, color='darkblue')
    ax1.fill_between(trades_df_sorted['exit_date'], cumulative_returns, alpha=0.3)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Date', fontsize=11)
    ax1.set_ylabel('Cumulative Return (%)', fontsize=11)
    ax1.set_title('Cumulative Strategy Returns Over Time', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Annual Returns Bar Chart
    ax2 = fig.add_subplot(gs[1, 0])
    colors = ['green' if x > 0 else 'red' for x in annual_returns.values]
    ax2.bar(annual_returns.index.astype(str), annual_returns.values, color=colors, alpha=0.7, edgecolor='black')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax2.set_xlabel('Year', fontsize=11)
    ax2.set_ylabel('Return (%)', fontsize=11)
    ax2.set_title('Annual Returns', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Monthly Returns Heatmap
    ax3 = fig.add_subplot(gs[1, 1])
    monthly_ret_pivot = monthly_returns.reset_index()
    monthly_ret_pivot['year'] = monthly_ret_pivot['year_month'].dt.year
    monthly_ret_pivot['month'] = monthly_ret_pivot['year_month'].dt.month
    monthly_ret_pivot = monthly_ret_pivot.pivot(index='year', columns='month', values='return_pct')
    
    sns.heatmap(monthly_ret_pivot, annot=True, fmt='.1f', cmap='RdYlGn', center=0, 
                ax=ax3, cbar_kws={'label': 'Return (%)'})
    ax3.set_title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Month', fontsize=11)
    ax3.set_ylabel('Year', fontsize=11)
    
    # 4. Trade Returns Distribution
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.hist(trades_df['return_pct'], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax4.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Break-even')
    ax4.axvline(x=trades_df['return_pct'].mean(), color='g', linestyle='--', linewidth=2, 
                label=f'Mean ({trades_df["return_pct"].mean():.2f}%)')
    ax4.set_xlabel('Return per Trade (%)', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('Distribution of Trade Returns', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Win/Loss Analysis
    ax5 = fig.add_subplot(gs[2, 1])
    win_loss_data = [
        results['metrics']['winning_trades'],
        results['metrics']['losing_trades']
    ]
    colors_pie = ['#2ecc71', '#e74c3c']
    wedges, texts, autotexts = ax5.pie(win_loss_data, labels=['Wins', 'Losses'], autopct='%1.1f%%',
                                         colors=colors_pie, startangle=90, textprops={'fontsize': 11})
    ax5.set_title(f'Win/Loss Ratio (Win Rate: {results["metrics"]["win_rate"]:.1f}%)', 
                  fontsize=14, fontweight='bold')
    
    out_dir = Path.cwd() / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_dir / 'backtest_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Backtest visualization saved")
    
    return fig