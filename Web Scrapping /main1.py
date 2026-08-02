import json
with open("sample.json","r") as file:
    data=json.load(file)
    # print(data)
    for emp in data["employees"]:
        if(emp["salary"]>60000):
            print(emp["name"])