import pandas as pd

class ShortTermStrategy:
    """
    Open a long/short position when the model gives a >60% probability of 
    positive/negative weekly return.

    Close the position after 5 trading days

    Max 2 open positions at the same time
    """
    def __init__(self, df, model, feature_cols, threshold=0.6, max_positions=2):
        self.df = df.copy()
        self.model = model
        self.feature_cols = feature_cols
        self.threshold = threshold
        self.max_positions = max_positions
        self.trades = []
        self.positions = []
    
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
            if current_idx - pos['entry_idx'] >= 5:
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