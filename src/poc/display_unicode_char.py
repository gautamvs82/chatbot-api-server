def print_secret_message(google_docs_url):
    import requests
    from bs4 import BeautifulSoup
    response = requests.get(google_docs_url)
    if response.status_code == 200:
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table')
        if table:
            x_max = 0
            y_max = 0
            data = []
            for row in table.find_all('tr'):
                row_data = [cell.get_text(strip=True) for cell in row.find_all(['td', 'th'])]
                data.append(row_data)
                # print("row_data:", row_data)
                if row_data[0] == "x-coordinate":
                    continue
                if int(row_data[0]) + 1 > x_max:
                    x_max = int(row_data[0]) + 1
                if int(row_data[2]) + 1 > y_max:
                    y_max = int(row_data[2]) + 1
            mat = []
            for y in range(y_max):
                row = []
                for x in range(x_max):
                    row.append(" ")
                mat.append(row)
            for (x_coordinate, unicode_char, y_coordinate) in data:
                if x_coordinate == "x-coordinate":
                    continue
                mat[int(y_coordinate)][int(x_coordinate)] = unicode_char
            for y in range(y_max - 1, -1, -1):
                for x in range(x_max):
                    print(mat[y][x], end="")
                print()
        else:
            print("No table found in the document.")
    else:
        print(f"Failed to fetch document. Status code: {response.status_code}")




if __name__ == "__main__":
    url = "https://docs.google.com/document/d/e/2PACX-1vTMOmshQe8YvaRXi6gEPKKlsC6UpFJSMAk4mQjLm_u1gmHdVVTaeh7nBNFBRlui0sTZ-snGwZM4DBCT/pub"
    #url = "https://docs.google.com/document/d/e/2PACX-1vSvM5gDlNvt7npYHhp_XfsJvuntUhq184By5xO_pA4b_gCWeXb6dM6ZxwN8rE6S4ghUsCj2VKR21oEP/pub"
    print_secret_message(url)
