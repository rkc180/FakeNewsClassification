from argparse import ArgumentParser
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen
from xml.etree import ElementTree

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    NoSuchElementException,
    NoSuchFrameException,
    StaleElementReferenceException,
    TimeoutException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


ARTICLE_LINK = 'a[data-testid="internal-link"]'
LATEST_UPDATES = '[data-analytics_group_name="Latest updates" i]'
LATEST_LINK = f'{LATEST_UPDATES} {ARTICLE_LINK}'
PAGINATION = f'{LATEST_UPDATES} [data-testid="pagination"]'
NEXT_PAGE = f'{PAGINATION} button[aria-label="Next Page"]'
CURRENT_PAGE = f'{PAGINATION} button[aria-current="page"]'
CONSENT_FRAME = 'iframe[id^="sp_message_iframe_"]'
ACCOUNT_PROMPT = 'iframe[title="Payment and account management"]'
ARTICLE_PARAGRAPH = '[data-component="text-block"] p, [data-component="layout-block"] p'
BYLINE_CONTRIBUTOR = (
    '[data-testid^="byline-contributors-contributor-"], '
    '[data-testid="byline-new-contributors"] .sc-b42e7a8f-7.kItaYD'
)
SECTIONS = [
    ('world/europe', 'world/europe'),
    ('us-canada', 'world/us_and_canada'),
    ('uk', 'uk'),
    ('world/australia', 'world/australia'),
    ('world/asia', 'world/asia'),
    ('world/africa', 'world/africa'),
    ('world/latin_america', 'world/latin_america'),
    ('world/middle_east', 'world/middle_east'),
]
DETAIL_COLUMNS = ['headline', 'author', 'published_date', 'text', 'link']


class BBCSignInRequired(Exception):
    pass


def create_browser(headless=True, user_data_dir=None):
    options = webdriver.ChromeOptions()
    options.binary_location = (
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
    )

    if headless:
        options.add_argument("--headless")
        options.add_argument("--window-size=1440,1000")
    if user_data_dir:
        options.add_argument(f"--user-data-dir={user_data_dir}")

    return webdriver.Chrome(options=options)


def remove_cookies(browser):
    try:
        frames = browser.find_elements(By.CSS_SELECTOR, CONSENT_FRAME)
        if frames:
            try:
                browser.switch_to.frame(frames[0])
                browser.find_element(By.CSS_SELECTOR, 'button[title="I do not agree"]').click()
            finally:
                browser.switch_to.default_content()
    except (NoSuchElementException, NoSuchFrameException, StaleElementReferenceException,
            ElementNotInteractableException, ElementClickInterceptedException):
        pass

    try:
        buttons = browser.find_elements(By.ID, 'bbccookies-continue-button')
        if buttons:
            buttons[0].click()
    except (StaleElementReferenceException, ElementNotInteractableException,
            ElementClickInterceptedException):
        pass


def extract_articles_from_page(browser, seen_links):
    extracted_data = []
    for article in browser.find_elements(By.CSS_SELECTOR, ARTICLE_LINK):
        link = article.get_attribute("href")
        if not link or article_key(link) in seen_links:
            continue

        try:
            headline = article.find_element(By.CSS_SELECTOR, "h2").text
            if not headline:
                continue
        except NoSuchElementException:
            continue

        try:
            summary = article.find_element(By.CSS_SELECTOR, "p").text
        except NoSuchElementException:
            summary = ""

        seen_links.add(article_key(link))
        extracted_data.append({"headline": headline, "summary": summary, "link": link})

    return extracted_data


def article_key(link):
    url = urlsplit(link)
    if url.hostname in {'www.bbc.com', 'www.bbc.co.uk'}:
        return url.path.rstrip('/')
    return link


def articles_from_feed(feed_section, seen_links):
    url = f'https://feeds.bbci.co.uk/news/{feed_section}/rss.xml'
    try:
        with urlopen(url, timeout=15) as response:
            items = ElementTree.parse(response).findall('./channel/item')
    except (URLError, TimeoutError, ElementTree.ParseError) as error:
        print(f"Could not read BBC's RSS feed for {feed_section}: {error}")
        return []

    articles = []
    for item in items:
        link = item.findtext('link', '').strip()
        headline = item.findtext('title', '').strip()
        if not link or not headline or article_key(link) in seen_links:
            continue
        seen_links.add(article_key(link))
        url_parts = urlsplit(link)
        articles.append({
            'headline': headline,
            'summary': item.findtext('description', '').strip(),
            'link': urlunsplit((url_parts.scheme, url_parts.netloc, url_parts.path, '', '')),
        })
    return articles


def account_prompt_visible(browser):
    return any(frame.is_displayed() for frame in browser.find_elements(By.CSS_SELECTOR, ACCOUNT_PROMPT))


def latest_links(browser):
    return browser.execute_script(
        'return Array.from(document.querySelectorAll(arguments[0]), link => link.href)',
        LATEST_LINK,
    )


def click_next_page(browser):
    if account_prompt_visible(browser):
        raise BBCSignInRequired
    button = browser.find_element(By.CSS_SELECTOR, NEXT_PAGE)
    try:
        browser.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
        button.click()
    except ElementClickInterceptedException:
        if account_prompt_visible(browser):
            raise BBCSignInRequired
        remove_cookies(browser)
        return False
    except ElementNotInteractableException:
        # Some section layouts prevent a pointer click on the enabled control.
        browser.execute_script("arguments[0].click()", button)
    return True


def extract_all_articles(base_url, seen_links, browser):
    browser.get(base_url)
    remove_cookies(browser)
    all_articles = []
    wait = WebDriverWait(browser, 15, ignored_exceptions=(StaleElementReferenceException,))
    wait.until(lambda driver: driver.find_elements(By.CSS_SELECTOR, ARTICLE_LINK))
    try:
        next_button = wait.until(lambda driver: driver.find_element(By.CSS_SELECTOR, NEXT_PAGE))
    except TimeoutException:
        print(f"No pagination controls loaded for {base_url}. Collecting the landing page.")
        return extract_articles_from_page(browser, seen_links)

    while True:
        all_articles.extend(extract_articles_from_page(browser, seen_links))
        if not next_button.is_enabled():
            return all_articles

        page = browser.find_element(By.CSS_SELECTOR, CURRENT_PAGE).text
        previous_links = latest_links(browser)
        try:
            wait.until(click_next_page, message=f"Could not click Next Page on {base_url} at page {page}")
        except BBCSignInRequired:
            print(f"BBC requires sign-in to continue browsing {base_url}.")
            return all_articles

        def page_updated(driver):
            if account_prompt_visible(driver):
                raise BBCSignInRequired
            links = latest_links(driver)
            current_page = driver.find_element(By.CSS_SELECTOR, CURRENT_PAGE).text
            return links and links != previous_links and current_page != page

        try:
            wait.until(page_updated, message=f"{base_url} did not load new stories after page {page}")
        except BBCSignInRequired:
            print(f"BBC requires sign-in to continue browsing {base_url}.")
            return all_articles
        next_button = wait.until(lambda driver: driver.find_element(By.CSS_SELECTOR, NEXT_PAGE))


def get_articles(user_data_dir=None):
    articles = []
    seen_links = set()
    with create_browser(headless=True, user_data_dir=user_data_dir) as browser:
        for section, feed_section in SECTIONS:
            url = f'https://www.bbc.com/news/{section}'
            print(f"\nNow extracting articles from {url}")
            all_articles = extract_all_articles(url, seen_links, browser)
            print(f"Extracted {len(all_articles)} articles from {url}")
            articles.extend(all_articles)
            if account_prompt_visible(browser):
                feed_articles = articles_from_feed(feed_section, seen_links)
                print(f"Added {len(feed_articles)} unique links from BBC's {feed_section} RSS feed.")
                articles.extend(feed_articles)
    return articles


def scrape_article(url, browser):
    browser.get(url)
    remove_cookies(browser)
    if account_prompt_visible(browser):
        raise BBCSignInRequired
    article_data = {}

    try:
        headline = browser.find_element(By.TAG_NAME, 'h1').text
        article_data['headline'] = headline
    except NoSuchElementException:
        article_data['headline'] = ""

    author_elements = browser.find_elements(By.CSS_SELECTOR, BYLINE_CONTRIBUTOR)
    article_data['author'] = ", ".join(element.text for element in author_elements)

    try:
        published_date = browser.find_element(By.CSS_SELECTOR, '[datetime]').get_attribute('datetime')
        article_data['published_date'] = published_date
    except NoSuchElementException:
        article_data['published_date'] = ""

    paragraphs = browser.find_elements(By.CSS_SELECTOR, ARTICLE_PARAGRAPH)
    article_data['text'] = " ".join(para.text for para in paragraphs)

    article_data['link'] = url
    if account_prompt_visible(browser):
        raise BBCSignInRequired
    return article_data


def scrape_articles(df, user_data_dir=None):
    scraped_data = []
    with create_browser(headless=True, user_data_dir=user_data_dir) as browser:
        for i, url in enumerate(df['link'], start=1):
            print(f"Scraping article {i} of {len(df)}")
            try:
                scraped_data.append(scrape_article(url, browser))
            except BBCSignInRequired:
                print(f"BBC requires sign-in to continue reading at {url}.")
                break
    return pd.DataFrame(scraped_data, columns=DETAIL_COLUMNS)


if __name__ == '__main__':
    parser = ArgumentParser(description="Collect BBC News links and article text.")
    parser.add_argument('--brave-user-data-dir', help="Brave user data directory already signed in to BBC News.")
    args = parser.parse_args()

    articles_all = get_articles(user_data_dir=args.brave_user_data_dir)
    print(f"Collected {len(articles_all)} unique article links")
    df_articles = pd.DataFrame(articles_all, columns=['headline', 'summary', 'link'])
    df_articles.to_csv('Data/bbc_articles.csv', index=False)
    scraped_df = scrape_articles(df_articles, user_data_dir=args.brave_user_data_dir)
    output = 'Data/scraped_bbc_articles.csv'
    if len(scraped_df) < len(df_articles):
        output = 'Data/scraped_bbc_articles.partial.csv'
    if not scraped_df.empty:
        scraped_df.to_csv(output, index=False)
        print(f"Saved {len(scraped_df)} articles to {output}")
