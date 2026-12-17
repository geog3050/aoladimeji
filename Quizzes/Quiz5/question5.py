sites = [
    ["Creek", 1.2],
    ["River", 3.5],
    ["Pond", 0.8],
    ["Lake", 2.6]
]

site_found = False

for site in sites:
    if site[1] > 2:
        print(site[0])
        site_found = True

if site_found == False:
    print("No sites have water depths greater than 2 meters.")