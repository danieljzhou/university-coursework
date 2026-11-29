
import numpy as np
import matplotlib.pyplot as plt

while True:
    num = input('Droplet Number: ')
    if num == 'stop':
        break
    original = open('droplet' + num + '.csv', 'r')
    rising = open('droplet' + num + '_rising.csv', 'w')
    falling = open('droplet' + num + '_falling.csv', 'w')

    lines = original.readlines()
    new_lines = []
    for line in lines:
        if not line == '#NV':
            new_lines.append(line)

    rising_start = int(input('Start of rising: '))
    rising_stop = int(input('End of rising: '))

    falling_start = int(input('Start of falling: '))
    falling_stop = int(input('End of falling: '))

    rising.writelines(new_lines[rising_start:rising_stop])
    falling.writelines(new_lines[falling_start:falling_stop])

    rising.close()
    falling.close()
    original.close()

    print('')
