import pandas as pd

def load_csv(path, col):
        df = pd.read_csv(path, parse_dates=['Date'])
        df.rename(columns={'Price': col}, inplace=True)
        df = df.set_index('Date').sort_index()
        return df[[col]]

def load_data():
    eua = load_csv('data/eua.csv', 'eua')
    ttf = load_csv('data/ttf.csv', 'ttf')
    stoxx = load_csv('data/stoxx.csv', 'stoxx')
    power = load_csv('data/power_de.csv', 'power')
    coal = load_csv('data/coal.csv', 'coal')

    df = eua.join([ttf, stoxx, power, coal], how='outer')
    df = df.ffill().bfill()
    return df.reset_index()