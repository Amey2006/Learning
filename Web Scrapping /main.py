import requests

URL="https://www.amazon.in/s?k=mobiles&rh=n%3A1389401031&ref=nb_sb_noss"
headers = {'User-Agent': 'Mozilla/5.0 (X11; CrOS x86_64 10066.0.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36'}
response = requests.get(URL, headers=headers)
# print(response.text)

# pyrefly: ignore [missing-import]
from bs4 import BeautifulSoup

soup = BeautifulSoup(response.text, 'html.parser')
# print(soup.prettify())  # prints well-formatted HTML
prices=soup.find_all('span',class_='a-price-whole')
if prices:    
       for price in prices:
            print(price.text)
