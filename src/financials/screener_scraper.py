import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from typing import Dict, Optional
import re


class ScreenerScraper:
    """Scraper for Screener.in fundamental data"""
    
    def __init__(self):
        self.base_url = "https://www.screener.in"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
    
    def get_stock_data(self, symbol: str) -> Optional[Dict]:
        """
        Fetch fundamental data for a stock
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE', 'TCS', 'INFY')
        
        Returns:
            Dictionary containing fundamental data
        """
        url = f"{self.base_url}/company/{symbol}/"
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract all fundamental data
            data = {
                'symbol': symbol,
                'company_name': self._get_company_name(soup),
                'current_price': self._get_current_price(soup),
                'market_cap': self._get_market_cap(soup),
                **self._get_key_ratios(soup),
                **self._get_quarterly_results(soup),
                **self._get_profit_loss(soup),
                **self._get_balance_sheet(soup),
                **self._get_cash_flow(soup),
                **self._get_shareholding_pattern(soup)
            }
            
            return data
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def _get_company_name(self, soup: BeautifulSoup) -> str:
        """Extract company name"""
        try:
            name_tag = soup.find('h1', class_='h2')
            if name_tag:
                return name_tag.get_text(strip=True)
        except:
            pass
        return "N/A"

    def _get_current_price(self, soup: BeautifulSoup) -> float:
        """Extract current stock price"""
        try:
            price_tag = soup.find('span', class_='number')
            if price_tag:
                price_text = price_tag.get_text(strip=True).replace(',', '')
                return float(price_text)
        except:
            pass
        return None
    
    def _get_market_cap(self, soup: BeautifulSoup) -> str:
        """Extract market capitalization"""
        try:
            # Find the market cap in the ratios section
            ratios = soup.find_all('li', class_='flex flex-space-between')
            for ratio in ratios:
                name = ratio.find('span', class_='name')
                if name and 'Market Cap' in name.get_text():
                    value = ratio.find('span', class_='number')
                    if value:
                        return value.get_text(strip=True)
        except:
            pass
        return "N/A"
    
    def _get_key_ratios(self, soup: BeautifulSoup) -> Dict:
        """Extract key financial ratios"""
        ratios = {}
        
        ratio_names = {
            'Market Cap': 'market_cap',
            'Current Price': 'current_price_ratio',
            'High / Low': 'high_low',
            'Stock P/E': 'pe_ratio',
            'Book Value': 'book_value',
            'Dividend Yield': 'dividend_yield',
            'ROCE': 'roce',
            'ROE': 'roe',
            'Face Value': 'face_value',
            'EPS': 'eps',
            'P/B': 'pb_ratio',
            'Debt to Equity': 'debt_to_equity'
        }
        
        try:
            ratio_elements = soup.find_all('li', class_='flex flex-space-between')
            
            for element in ratio_elements:
                name_tag = element.find('span', class_='name')
                value_tag = element.find('span', class_='number')
                
                if name_tag and value_tag:
                    name = name_tag.get_text(strip=True)
                    value = value_tag.get_text(strip=True)
                    
                    # Map to our standardized names
                    for key, standard_name in ratio_names.items():
                        if key in name:
                            ratios[standard_name] = value
                            break
        except Exception as e:
            print(f"Error extracting ratios: {e}")

        return ratios 

    def _get_quarterly_results(self, soup: BeautifulSoup) -> Dict:
        """Extract latest quarterly results"""
        quarterly_data = {}
        
        try:
            # Find quarterly results table
            tables = soup.find_all('table', class_='data-table')
            
            for table in tables:
                header = table.find_previous('h2')
                if header and 'Quarterly Results' in header.get_text():
                    # Get the latest quarter (first data column)
                    rows = table.find_all('tr')
                    
                    for row in rows:
                        cells = row.find_all(['th', 'td'])
                        if len(cells) >= 2:
                            metric = cells[0].get_text(strip=True)
                            latest_value = cells[1].get_text(strip=True)
                            
                            # Map common metrics
                            metric_map = {
                                'Sales': 'quarterly_sales',
                                'Operating Profit': 'quarterly_operating_profit',
                                'Net Profit': 'quarterly_net_profit',
                                'EPS in Rs': 'quarterly_eps'
                            }
                            
                            for key, value in metric_map.items():
                                if key in metric:
                                    quarterly_data[value] = latest_value
                                    break
        except Exception as e:
            print(f"Error extracting quarterly results: {e}")
        
        return quarterly_data
    
    def _get_profit_loss(self, soup: BeautifulSoup) -> Dict:
        """Extract annual profit & loss data"""
        pl_data = {}
        
        try:
            tables = soup.find_all('table', class_='data-table')
            
            for table in tables:
                header = table.find_previous('h2')
                if header and 'Profit & Loss' in header.get_text():
                    rows = table.find_all('tr')
                    
                    for row in rows:
                        cells = row.find_all(['th', 'td'])
                        if len(cells) >= 2:
                            metric = cells[0].get_text(strip=True)
                            latest_value = cells[-1].get_text(strip=True)  # Get most recent year
                            
                            metric_map = {
                                'Sales': 'annual_sales',
                                'Operating Profit': 'annual_operating_profit',
                                'Net Profit': 'annual_net_profit',
                                'EPS in Rs': 'annual_eps'
                            }
                            
                            for key, value in metric_map.items():
                                if key in metric:
                                    pl_data[value] = latest_value
                                    break
        except Exception as e:
            print(f"Error extracting P&L: {e}")

        return pl_data

    def _get_balance_sheet(self, soup: BeautifulSoup) -> Dict:
        """Extract balance sheet data"""
        bs_data = {}
        
        try:
            tables = soup.find_all('table', class_='data-table')
            
            for table in tables:
                header = table.find_previous('h2')
                if header and 'Balance Sheet' in header.get_text():
                    rows = table.find_all('tr')
                    
                    for row in rows:
                        cells = row.find_all(['th', 'td'])
                        if len(cells) >= 2:
                            metric = cells[0].get_text(strip=True)
                            latest_value = cells[-1].get_text(strip=True)
                            
                            metric_map = {
                                'Total Assets': 'total_assets',
                                'Total Liabilities': 'total_liabilities',
                                'Equity Capital': 'equity_capital',
                                'Reserves': 'reserves'
                            }
                            
                            for key, value in metric_map.items():
                                if key in metric:
                                    bs_data[value] = latest_value
                                    break
        except Exception as e:
            print(f"Error extracting balance sheet: {e}")
        
        return bs_data
    
    def _get_cash_flow(self, soup: BeautifulSoup) -> Dict:
        """Extract cash flow data"""
        cf_data = {}
        
        try:
            tables = soup.find_all('table', class_='data-table')
            
            for table in tables:
                header = table.find_previous('h2')
                if header and 'Cash Flow' in header.get_text():
                    rows = table.find_all('tr')
                    
                    for row in rows:
                        cells = row.find_all(['th', 'td'])
                        if len(cells) >= 2:
                            metric = cells[0].get_text(strip=True)
                            latest_value = cells[-1].get_text(strip=True)
                            
                            metric_map = {
                                'Operating Activities': 'operating_cash_flow',
                                'Investing Activities': 'investing_cash_flow',
                                'Financing Activities': 'financing_cash_flow'
                            }
                            
                            for key, value in metric_map.items():
                                if key in metric:
                                    cf_data[value] = latest_value
                                    break
        except Exception as e:
            print(f"Error extracting cash flow: {e}")
        
        return cf_data

    def _get_shareholding_pattern(self, soup: BeautifulSoup) -> Dict:
        """Extract shareholding pattern"""
        shareholding = {}
        
        try:
            # Find shareholding section
            sections = soup.find_all('section')
            
            for section in sections:
                header = section.find('h2')
                if header and 'Shareholding Pattern' in header.get_text():
                    # Extract promoter and FII/DII holdings
                    text = section.get_text()
                    
                    # Use regex to find percentages
                    promoter_match = re.search(r'Promoters[:\s]+(\d+\.?\d*)%?', text)
                    fii_match = re.search(r'FIIs[:\s]+(\d+\.?\d*)%?', text)
                    dii_match = re.search(r'DIIs[:\s]+(\d+\.?\d*)%?', text)
                    
                    if promoter_match:
                        shareholding['promoter_holding'] = f"{promoter_match.group(1)}%"
                    if fii_match:
                        shareholding['fii_holding'] = f"{fii_match.group(1)}%"
                    if dii_match:
                        shareholding['dii_holding'] = f"{dii_match.group(1)}%"
        except Exception as e:
            print(f"Error extracting shareholding: {e}")
        
        return shareholding
    
    def scrape_multiple_stocks(self, symbols: list, delay: float = 2.0) -> pd.DataFrame:
        """
        Scrape data for multiple stocks
        
        Args:
            symbols: List of stock symbols
            delay: Delay between requests in seconds (be respectful!)
        
        Returns:
            DataFrame with all stock data
        """
        all_data = []
        
        for i, symbol in enumerate(symbols):
            print(f"Scraping {symbol} ({i+1}/{len(symbols)})...")
            
            data = self.get_stock_data(symbol)
            if data:
                all_data.append(data)
            
            # Be respectful - add delay between requests
            if i < len(symbols) - 1:
                time.sleep(delay)
        
        df = pd.DataFrame(all_data)
        return df
    

if __name__ == "__main__":
    scraper = ScreenerScraper()
    
    # Example 1: Single stock
    print("=" * 60)
    print("Fetching data for RELIANCE...")
    print("=" * 60)
    
    reliance_data = scraper.get_stock_data('RELIANCE')
    if reliance_data:
        for key, value in reliance_data.items():
            print(f"{key}: {value}")
    
    print("\n" + "=" * 60)
    print("Fetching data for multiple stocks...")
    print("=" * 60)
    
    # Example 2: Multiple stocks
    stock_list = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK']
    
    df = scraper.scrape_multiple_stocks(stock_list, delay=2.0)
    
    print("\nDataFrame Summary:")
    print(df.head())
    
    # Save to CSV
    # df.to_csv('/home/claude/screener_data.csv', index=False)
    df.to_csv('fundamental_data_reliance.csv')
    print("\nData saved to screener_data.csv")
    
    # Display key metrics
    if not df.empty:
        print("\n" + "=" * 60)
        print("Key Metrics Summary:")
        print("=" * 60)
        
        key_columns = ['symbol', 'company_name', 'current_price', 'pe_ratio', 
                      'roe', 'roce', 'debt_to_equity']
        
        display_cols = [col for col in key_columns if col in df.columns]
        if display_cols:
            print(df[display_cols].to_string(index=False))