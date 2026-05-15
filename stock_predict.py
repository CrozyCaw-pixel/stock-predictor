import pygame
import threading
import requests
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from textblob import TextBlob

# ============================================================
# CONFIG
# ============================================================

PRICE_LOOKBACK_DAYS = 60

YAHOO_NEWS_URL = "https://finance.yahoo.com/quote/{}/news"
YAHOO_PR_URL = "https://finance.yahoo.com/quote/{}/press-releases"

# ============================================================
# CORE ANALYSIS LOGIC
# ============================================================

def fetch_price_data(ticker):

    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=PRICE_LOOKBACK_DAYS)

    # Force US region headers (fixes GFS and many others)
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept-Language": "en-US,en;q=0.9"
    }

    # --- Attempt 1: Standard download ---
    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            headers=headers
        )
        if not df.empty and "Adj Close" in df.columns:
            return df
    except:
        pass

    # --- Attempt 2: Use Ticker().history() ---
    try:
        df = yf.Ticker(ticker).history(period="3mo")
        if not df.empty and "Close" in df.columns:
            # Normalize to Adj Close
            df["Adj Close"] = df["Close"]
            return df
    except:
        pass

    # --- Attempt 3: Use max period ---
    try:
        df = yf.Ticker(ticker).history(period="1y")
        if not df.empty and "Close" in df.columns:
            df["Adj Close"] = df["Close"]
            return df
    except:
        pass

    # If all fail:
    raise ValueError(f"Yahoo Finance returned no usable price data for ticker '{ticker}'.")



def monte_carlo_forecast(df, days_forward, sims=10000):
    last_price = df["Adj Close"].iloc[-1]

    returns = df["Adj Close"].pct_change().dropna()
    mu = returns.mean()
    sigma = returns.std()

    final_prices = []
    for _ in range(sims):
        path = np.random.normal(mu, sigma, days_forward)
        price = last_price * np.prod(1 + path)
        final_prices.append(price)

    final_prices = np.array(final_prices)
    return {
        "min": float(np.percentile(final_prices, 5)),
        "median": float(np.percentile(final_prices, 50)),
        "max": float(np.percentile(final_prices, 95)),
    }


def scrape_yahoo_headlines(url):
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        items = soup.select("h3 a, h3 span")
        headlines = [i.get_text(strip=True) for i in items if i.get_text(strip=True)]
        return headlines[:20]
    except:
        return []


def fetch_news_headlines(ticker):
    news = scrape_yahoo_headlines(YAHOO_NEWS_URL.format(ticker))
    pr = scrape_yahoo_headlines(YAHOO_PR_URL.format(ticker))
    return news + pr


def analyze_sentiment(headlines):
    if not headlines:
        return 0.0
    sentiments = [TextBlob(h).sentiment.polarity for h in headlines]
    return float(np.mean(sentiments))


def analyze_stock(ticker):
    # Fetch price data safely
    df = fetch_price_data(ticker)

    # Ensure Adj Close exists
    if df is None or df.empty or "Adj Close" not in df.columns:
        raise ValueError(f"Yahoo Finance returned no price data for ticker '{ticker}'.")

    # Monte Carlo forecasts
    week = monte_carlo_forecast(df, 5)
    month = monte_carlo_forecast(df, 21)
    year = monte_carlo_forecast(df, 252)

    # Yahoo Finance headlines (News + Press Releases)
    headlines = fetch_news_headlines(ticker)
    sentiment = analyze_sentiment(headlines)

    return {
        "ticker": ticker,
        "last_close": float(df["Adj Close"].iloc[-1]),
        "sentiment": sentiment,
        "headlines": headlines[:10],
        "week": week,
        "month": month,
        "year": year
    }


# ============================================================
# PYGAME UI
# ============================================================

pygame.init()
WIDTH, HEIGHT = 900, 600
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Stock Forecast UI")

FONT = pygame.font.SysFont("consolas", 20)
FONT_SMALL = pygame.font.SysFont("consolas", 16)

BG = (20, 20, 30)
WHITE = (230, 230, 230)
INPUT_BG = (40, 40, 60)
BTN = (70, 130, 180)
BTN_H = (90, 150, 210)


class InputBox:
    def __init__(self, x, y, w, h, placeholder=""):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = ""
        self.placeholder = placeholder
        self.active = False

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(e.pos)
        if e.type == pygame.KEYDOWN and self.active:
            if e.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif len(self.text) < 10:
                self.text += e.unicode

    def draw(self):
        pygame.draw.rect(SCREEN, INPUT_BG, self.rect, border_radius=4)
        pygame.draw.rect(SCREEN, (120, 120, 160), self.rect, 1, border_radius=4)
        txt = self.text if self.text else self.placeholder
        col = WHITE if self.text else (150, 150, 170)
        SCREEN.blit(FONT.render(txt, True, col), (self.rect.x + 8, self.rect.y + 6))


def draw_button(rect, label):
    color = BTN_H if rect.collidepoint(pygame.mouse.get_pos()) else BTN
    pygame.draw.rect(SCREEN, color, rect, border_radius=4)
    SCREEN.blit(FONT.render(label, True, WHITE), (rect.x + 10, rect.y + 6))


def wrap(text, width):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if FONT_SMALL.size(cur + " " + w)[0] <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main():
    clock = pygame.time.Clock()

    ticker_box = InputBox(40, 40, 200, 36, "Ticker (AAPL)")
    btn_rect = pygame.Rect(260, 40, 140, 36)

    result = None
    loading = False
    error = None

    def run_analysis(t):
        nonlocal result, loading, error
        try:
            result = analyze_stock(t)
            error = None
        except Exception as e:
            result = None
            error = str(e)
        loading = False

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False

            ticker_box.handle(e)

            if e.type == pygame.MOUSEBUTTONDOWN and btn_rect.collidepoint(e.pos):
                t = ticker_box.text.strip().upper()
                if not t:
                    error = "Ticker required"
                else:
                    loading = True
                    threading.Thread(target=run_analysis, args=(t,), daemon=True).start()

        SCREEN.fill(BG)

        ticker_box.draw()
        draw_button(btn_rect, "Analyze")

        # Status
        if loading:
            status = FONT.render("Loading...", True, WHITE)
        elif error:
            status = FONT.render("Error", True, (220, 80, 80))
        elif result:
            status = FONT.render("Done", True, (80, 200, 120))
        else:
            status = FONT.render("Idle", True, WHITE)

        SCREEN.blit(status, (420, 46))

        # Results panel
        pygame.draw.rect(SCREEN, (30, 30, 45), (40, 100, WIDTH - 80, HEIGHT - 140), border_radius=6)

        y = 110
        if error:
            SCREEN.blit(FONT_SMALL.render(error, True, (220, 80, 80)), (50, y))
        elif result:
            lines = [
                f"{result['ticker']} Forecast",
                f"Last close: {result['last_close']:.2f}",
                "",
                "--- 1 Week ---",
                f"Min:    {result['week']['min']:.2f}",
                f"Median: {result['week']['median']:.2f}",
                f"Max:    {result['week']['max']:.2f}",
                "",
                "--- 1 Month ---",
                f"Min:    {result['month']['min']:.2f}",
                f"Median: {result['month']['median']:.2f}",
                f"Max:    {result['month']['max']:.2f}",
                "",
                "--- 1 Year ---",
                f"Min:    {result['year']['min']:.2f}",
                f"Median: {result['year']['median']:.2f}",
                f"Max:    {result['year']['max']:.2f}",
                "",
                "--- News Sentiment ---",
                f"Sentiment: {result['sentiment']:+.2f}",
                "",
                "--- Headlines ---",
            ]

            for h in result["headlines"]:
                lines.append(f"- {h}")

            for line in lines:
                for w in wrap(line, WIDTH - 120):
                    SCREEN.blit(FONT_SMALL.render(w, True, WHITE), (50, y))
                    y += 20

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
