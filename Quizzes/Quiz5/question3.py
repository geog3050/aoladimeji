mylist = [2, 8, 64, 16, 32, 4, 16, 8]

duplicates = False

for value in mylist:
    if mylist.count(value) > 1:
        duplicates = True
        break

if duplicates:
    print("The list provided contains duplicate values")
else:
    print("The list provided does not contain duplicate values")