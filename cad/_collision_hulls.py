"""Precomputed 26-direction outer convex polytopes for pure-numpy self-collision detection.

Every hand, finger, and thumb rigid link's locked STL mesh is partitioned by clipping its triangles
against axis-aligned slabs (2 Z-slabs per phalanx, 3 Z-slabs per knuckle, 1 per coupler, 6x5 X-Z
grid for the palm assembly) via Sutherland-Hodgman polygon clipping, then wrapping each slab's
clipped vertices in a 26-direction outer half-space polytope padded by +0.03 mm (stored as integer
microns). Every triangle (vertices, edges, and interior) of every locked STL lies strictly inside
the union of its link's polytopes (verified directly by exact half-space polygon subtraction in
tests/test_clash.py::test_collision_outer_polytopes_strictly_contain_every_locked_stl_vertex),
mathematically guaranteeing zero false negatives against FCL while achieving >92% acceptance of
collision-free poses and 100% acceptance of all built-in app presets with numpy-only runtime deps.
"""

from __future__ import annotations

import base64
import struct
import zlib
from functools import lru_cache

import numpy as np

_BLOB_B64 = (
    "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"
    "kTFp0TVzLM5Jiw6a49zEOCctMiYtumO6OYITIZ0y3bmGcU6EZOjQEdOXBncMsDgnVDLqqUmLojvtbpiM53rYGPngpN0lX9hM"
    "45kyX4CfWKl1oi7mk5ED5mfBPp91khlnnWTU+fzAUCc5o6vGHzR98B9Mn66Z7hzEOPeNjH1bbXXONUckTX+16c+xOPTzLJ/9"
    "JTPO/pJ1kka3OWmRMSGBOWnRQRnOQZ6Zw0mLDB24gJMimXFOinQWpkO6yTNzOCmSoXMoDtPzoThMz3QZdMiMc6Il47NwDXQm"
    "ZQcHHTanME5GPphr0UHM57pk5nBdMnSeN80p2YEXWpz7Qwcd7hoc5Jk53B8ydFZbndAnM87+0kEZzkGemcP+knWSpmuqyoOD"
    "bngyOKjS4jcf0UmLrmGckxZdU+XchEmLrqlyboI+HVRWHpxS5pxS5Rg6dEqlc0qZc0qZcwdyftkqilDz2Z8oQx98Tyt9ejLy"
    "ewvPz9TutVumfNUh/Wxu/xAHM542IOiAqdNCuOBLzQFzXbqv0rmvrDy4rMy5rNI5q8rxzc8GZ5WVBweVOQdVOZ6wJbimyrkJ"
    "OnRQpcVR86QtwTWMgxlnf8nQz4+S7pwkF8xS5jkJbm3nZNKdk0l3TibdOZl052StfRZnda07t2vduV3rzu064Yesnjqr4W1j"
    "zgt1ti7j/LvtOjdHPPNj2YU5cXzgqsB4rqHnKq83vn6Z1jZ1kEyj9nfwYP4d/Mprgg6YOWCfwxpWXROei4x6xk8M64K5LpjP"
    "BebvHEyw/OqbAq+bpczfdQCPMR0w9xbM33UoF37MdMjQKTedTpYDHfS0fGLob7npMIe/e0FGneognpNJd04m3TmZdOdk0p2T"
    "SXdOJt05mXTnZK07z2vdeV7rzvNad57XuvO81p3ndW6+qHPzRZ2bL+rcfHHA/txCh4zn+sIY+V/Yn0lotj5L4/gsmL+LiK4y"
    "n5xncX6WzHzWSWacdZJTf/c/MdRJ7mlx/g4neYDFuW9kxrlvZOiUW21zzRH8HdRy05xjcf4OKh00x7mJcfaXrHNQ0p2TSXdO"
    "Jt05mXTnZNKdk0l3TibdOZl052StO+dr3Tlf6875WnfO17pzvtad87XunK9153ydm03q3GxS5+aROjeP1Ll5pM7NI3RQhnMQ"
    "PkvXZDg3IZ+uYQ7XpWsY57p0TYZzU+rv/k0z07lpYXlwEHTIy8qDgxjn/tA1mc5N0KFrMp2bGOfvoJIXlQcHZTg3Mc7+knUO"
    "SrpzMunOyaQ7J5PunEy6czLpzsmkOyeT7pysded5rTvPa915Xmv6d2wJrmEczDjP+Vp3zte5+YI89dngpjKLDzb9Ojd3kBnn"
    "DELGc90yJuSAGZ8+JmiCWeefxoQawC0l58ItwX2Vzn1lznFlzmWVzllVjp97KripzLmpzDmoyvH0dcE1Vc5N0KFrKi2OOm9b"
    "F1xT6dzEOPtLhn5+VGBnY4n8Z4E7J8Gbfq/nZIE7J8H8Xf4Cd2YWmCp+l5+M3+UvtjMc+sXuPC82fZzVxe48LzZ9xnm2F9uu"
    "QJ8M/RLTRKzEzRrgDaZf4uYOMP8tRYmbQUpME/+Wgpz6txSVQQfMz064L6wLxkzx8qVRVHpfeF4y6jkrGUVXVMYxZgcw63ly"
    "XhT99LQoOvafyqwhuzbUBmY9ObXa+WeMuT85loN/40LG/vQTxu+doh4yagCjZqzVzzQft3zUwzj728/qgT5Z/61GgTsnC9w5"
    "WeDOyQJ3Tha4c7LAnZMF7pwscOdksTvni905X+zO+WJ3zhe7c77YnfPF7pwvdud8iZtTStycUuLmlBI3p5S4OaXEzSklbk4p"
    "cXMKukd9MuPUJw+wOPXJjFOfDJ2c2rA/5J4W5/6QB1ic+0NmnPtDhk6/2tBfMuPsLznP4uwvmXH2l6xzUIE7JwvcOVngzskC"
    "d04WuHOywJ2TBe6cLHDnZLE754vdOV/szvlid84Xu3O+2J3zxe6cL3bnfImbU0rcnFLi5pQSN6eUuDmlxM0pJW5OKXFzCl2T"
    "4dzEOPXJy8qDgxinPl2T4dwEHbom07lpYXlwEHTIy8qDgxjn/tA1mc5N0KFrMp2bGGd/yYvKg4MynJsYZ3/JOgcVuHOywJ2T"
    "Be6cLHDnZIE7JwvcOVngzskCd04Wu/O82J3nxe48Lzb9e9YF15Q5NzHOc77YnfMlbr4ocfNFiZsvyPesC+6odK5B/W+Xqs7p"
    "S5TnfqH1PPDL8Fkw82t+GXLArJMuq3TugyZdVmbx730Yx61WBJeVOZdVOmdVOe63JLipzLmpzDmoyvHeF4JrqpyboEPXVFoc"
    "9Rx4Ibim0rmJcfaXDP3MtGhc6egxM34+atK0yRPGTMmPpqRF0VuH43j8Ufn5yTgPfzsojBj+O/ml8RqvaaZ5ZMbPaKl5ZOjM"
    "Ev6r6ZMZRwz/nfzueI1Dk3Ew4xeYPhk6s03zBomTT7H4DaZPhg74YdMnMw5N6oChs7xF0CczTn0ydMDUJzNOfTJ0nm8R9oec"
    "Z3HuDxk6YO4PmXHuDxk6q1uE/pIZZ3/J6OPqFqG/ZMbZXzJ02jQzR40ed8vU6ybkR49tFWvukwVbRw28Ikc5d38cbzc+8nUc"
    "X5umfJWIkT9qH0XM6dkhik7ODFwr8a9N54JcZeSD790Rx8d303wy8tcJP99Vc9ZZ/IDEf7s7jvfXa51k1Pmu8QHjws90rZV7"
    "tc7+8jUChs62VjJc7tdn2fR5HINbHScDv3Cv/aqDHPBhy9nYNooYBzO+RfiIY+oMbBdFXBfMdft1UB3UCWad11kcz0XGc53S"
    "WUxi+wDmPtxijH0jY99ayv9xn8Hc5+uF2V8y9K+3/O3G7C+Y/b3edJjD/pKxbn60TbqaLUq5shr5rUHKWOEEi193QH5sG6J8"
    "rewMGSswZ4NwruMHBwUHpTsHgQt2qGZpkTI0wWuF3+qqOmTo0Fnp5izEse6Nu+L47g76WTDip0hta8RNZ3ymz0XGc71rjM/S"
    "cdDsvVfjJw9Rnrlba/tQ6mIczDhcQB06Ajr5Fs91jHXndYwi1glmnXRKujmFz/V941zH2IcVwtw3MPeNDkp3DgJ3FWZ/yain"
    "q+WfYHH2F8z+djUd5rC/ZNTTgV9J40qnjpkycczocddNHZMfxZvjOEvMOkH+YJFfP015hHCbHyhH8s13J36hBCx/0Mi5skXM"
    "uU+4XXrgR0WncovqPPIDZeSD92yL4//K1nwy8ku3x/GxbpoDRvwE4aRY5q5PtU4y6vzUGDngZvW61vi9WnOW/GeKpWbwTfJ/"
    "aY6hn5Rv8wl7VYd87Cv9bLVsMeNgxh8Upg6YOjXCXDfFlnNCR9VBnWDWWWpxPBcZz5XMkrVsH8Dchw5dlLFvZOzbVGk39xmc"
    "Y/uc1l3Wt/6SoQ9mf8Hsb4qtv+Ac6y+Y/SVj3fzodunqlaI0RbLI549UxgqTLH5Mvvq236jcXKohwxHMeV3+8GQnAp98RXDQ"
    "SOcg8JStqrl5nDI0wdOEr9mrNYC/sRxwS5fzSjfV/5twu2xdl7y2ODhxpDkRcdS5RVy271N9XvK/itV94EnOiSOt24yz84h3"
    "t/gUx9Bh50da57nuuTnKqJOMOucK83nBfF4wnxfM571PmPsG5r7RQSOdg8CzhdlfMtaabfmTLM7+gtnf2abDHPaXjHoym9sX"
    "002l00bdNEG+k5ZsiOMnpNOTXoxj8qK3lBcLP2H8B+GbLOcKUSSXCDNnuDB1wNB5SbjG9MmMQ3+5MXTI402HjPxX7LNPGD9h"
    "n33F1iKPt3rOOKA11/9BGTWD+x9Qna+NF1sOuMTlQAc5q2Q4YD6Y+WDmg5n/ljDXBXPdQb1UB7WBWT+Y9YNZ/xDLxz6QF1mc"
    "+wbmvg2xzzKf+zbM1kKczDj7C2Z/wezvMNNnDvtLhk5wUPKt4KBfrA8OqrL4OBkfh+wNrmEczDhUk85N5+4Nrkk6N0GfDiq3"
    "OPSH7Q1uKnfOYny86ZOhT2dVOZdVrA8uK7f4WNOn48qd+xgfb89FxnOx81VvBYY+XVBucerTEeXOHYxTnwx9uiPpXIP9oVPK"
    "Lc79oWvKnYMY5/6QsT90TdK5Cfp0UJXF2V+6hnH2l65JOjdBXx10KmaFw9p58FEZ2MHNJNbb3NFc+IN2Go/l/08usVGVrunj"
    "+Bdfa7ezTJ8M/ZdMP8vcAf0d7TQOfTL0s5yD+jiG/iumiXmFjHMdHNsMA45MH9yslerTQVnOQb0dV3yt3aY+Gfpg6oOpD6Y+"
    "HZTlHNTbMfSHmCb2h4z9AXN/wNwfMPeHDspyDurjGPuDbrO/ZOgPM/3e5g72d5jpk9lfuqaPY+i35bg9ecqkGeMm4g6g2cY4"
    "vmOPbjP5wmHKp8jH9xpzFEuxjWLg7vJTBHNOl8FgaevA638WRRduUp3+xcrIB++XwaJnruaTkX+q/MRz7ATNASPe8fIoelx+"
    "atu0Resko84JO5WRA272ia41YZfW3EXWTrF8Dly6S/MHYLTdpVZhvJnLwbrIScqgwHww88HMBzO/uqPaC/EUW051J9VBnWDW"
    "+fPOGocWGc/1gQwi3Acw9+H4bGXsGxn79j895CdA22cw9/lYzyhif8nQB7O/YPY3xdZfMPsLZn/JWDc/GihdzROlTFmNXP2k"
    "MlbIsDhMe8tSZZiWjBWYs1LGwT8PD/zkguCgry4PDgK/KD/QPbJb1wJD/+iz8sOH7GC7HNUhQ2f8Vl33988pI17zuOyuuC/n"
    "qPzh/Yvyr1vIH9K/BCdiLTDyUec4cdm+rfq85B2/VfeBkUMnfmXdZpydR/whi0OHDB12HjlgrnuqdJt1gllnTY5+CeC5wHyu"
    "u3KVsQ9k7MN58oMS9w3MfaODsC4dBF4pzP6S8dmVlp9hcfYXzP6uNB3msL9k1NM2LZo4bvToCWO+/aZ70rSmb7rb3Nb0TTfj"
    "jW+6odPUTTfjjW+6u9/W9E03441vuqHT1E33lGlN33RDp6mbbsYb33RDp6mbbsYb33RDp6mbbsYb33RDp6mb7knTmr7phk5T"
    "N92MN77phk5TN92MN77pRh+buulmvPFNN3Qym9FSvOr+u3wRjJWfC4/I1xf5gZ7K84RfNcZV6Jg05bPka5C8uEMUMeewXYWS"
    "b5X4aVtVp28vZeSDl8rP6NvsypaM/DZyhM3tpjlgxNdIvIP8wexar3WSUeclxmuMp9XrWl33aJ0dDsn/f4/qvPy9KPrpvnDV"
    "DeYV9cX7VAc5YF5pLz1etCwOZnzZ8eGqG0ydbe2jiOuCue4zHVQHdYJZ5x6L47nIeK6D8uXAfQBzHy7OUsa+kbFv78uXGPcZ"
    "zH3+sXzBsb9k6IPZXzD7C2Z/wewvmP0lY938KFu6+qAoHSerkR8qUsYKzS2+YX8cb/yJch/ZGTJWYM4fhY9zfHVRcND+nsFB"
    "4Nu2q+agS5ShCU4X1/ymm+qQoUNn7TeXIY51H5Mj6bKO+lkw4vultv8QN42u1+ci47kuMcZn6Tho1u7R+L6fKD+zS2u7Wupi"
    "HMw4XEAdOgI6f7Y41iVj3evlKGSdYNZJp+w31/C5vjQ+zjH24ZfiGu4bmPtGB+3vGRwErsexaf0lo556y29ucfYXzP7Wmw5z"
    "2F8y6unY8J3073fdLWR0mS7HaAf57iLfcobya8L/MMaANkeGshZ2101Okz1izmzhthmBB0v8SdMZ118Z+eDPZaSZdoLmk5H/"
    "q21xvDlbc8CIvy/xveKZuZ9onWTU+bNdyu8b9/hU15q+J9x1p9junGfs0fx7mkcRmHfXM2xIJWNd5MyRPWY+mPlg5oOZf0/7"
    "cNedYsv5U0fVQZ1g1tm+k8bxXGQ8161dooj7AOY+ZHZVxr6RsW9XyijFfQZzn48Is79k6B+x/H8Ys79H7K6bzP6C2V8y1s2P"
    "HpKu/kOUCmQ18nkTlbHCYIvjLvT2Gcq4CyVjBeb8Uv70/OPswF+OCg7q6xwEnm/353fepgxN8ALhv+7RGsDfWA64pcu5P1v1"
    "m8u33efZui65elRwYl9zIuKo8xJxWean+rzkB0ap+8DIoRPxWXSbcXYe8WcsXuAYOux8X+s81z2ao4w6yajzWjkn+LxgPi+Y"
    "zwvm846ye2nER9m9NJgO6uscBB4nzP6SsdY4yx9scfYXzP6OMx3msL9k1NO2Ob+ZGi67n/s4jpdIq497MY7J8Srlp4Wbvej4"
    "LeVLRZLxFFt8mDB1wNB5Tfg3pk9mHJod31KGDnm06ZCRv9I+i7VWWp0djYfZZ1daPnLe3K/6uxYrQx+8ar/qRH9Q/m/LAV/m"
    "cqCDnP5t5aCxfDDzwcwHM3+AMNcFc92BJ6oOagOzfjDrB7P+sy0f+0DGPoC5b2Du29n2WeZz3y6ytRAnM87+NvBbyuxvA1uc"
    "/SVDJz961rqxW/4b+cmPlKG6w+L7D0rOHmWoMo5dZByq1AHvkPir1nnEydB/1TSPWQ50yKNNhwwdOm7tquA48Oum+dRHyntM"
    "83WrgTza6qQTt68KTly7KjiRjHzksPNk5rPzZOafZfmoB8x6zrJ8MuuhI9auCo4An2M6ux1j38DcNzD37RxqrgqMfRtqNSNO"
    "hs5QW3eHxdnfoVYD4+zvUKufOuyvOoiXoWRchoJ5AQq+Qvg9cwovQ+mg95yD1jq++7C6gJe5ZOi/+nG44H7V9F8xB/Eyl856"
    "xTlrrWPov/5xuOwm42AH8wI65SbTB/Mymi57xbnsPcdzDmu3qU+GPpj6KXeYPpj6dM0rzjXvOYb+OSeGy24y9gfM/QFzf8Dc"
    "HzroFeegtY6xP+g2+0uG/tATwwX3UNN/z5zC/tJB7zkHrXUM/eMbBu5w2522IY7XyQ8zS2QfyB+NUJ4jn7/nKmUOYym2YQzc"
    "QX6QYM7pMhr8pU3gm0Tn8o2qs/5qZeSD98lQ2bO75pOR399+Kww5YMSXiP438oPeps1aJxl1rt5h8auU227VtabsDLfdKbZb"
    "56k7NX+A7BuYt9fgZi4H6yKnErfUlg9mPpj5YObf1yncdqfYchKdVQd1glnncVkWbxUYz7XKfsMNOWDuQ7sTlLFvZOzbH+UH"
    "Nu4zmPscyw9d7C8Z+mD2N+4Vhu0UW3/B7C+Y/SVj3fyoQLp6N75JZDVyzf8oY4VnLA4Hd/ybMlxLxgrMeVYGwuLrAo/8U3DQ"
    "Aucg8Jub5MeBXbrWm3abPv/vUfRr2cEWuapDhk6LT3Xd919XRvydZ4LjFpjjEEc9Dwi/eSyOx6xUniwDJPhNcdmRLfq85Jol"
    "6j4wPksnQhPdZpydR3yAxZ91DJ2J0m2uC+a6dMQCcwTrPJKt3wJ4LjCfa1J3ZewDGfswoIfk2b4NsFtq7BsdtMA5CLxCmP0l"
    "47MrLP8Zi7O/YPZ3hekwh/0lo57MtGjyuNKbbvv2y+5ZlzV92d2ruOnLbsYbX3ZDp6nLbsYbX3Ynipu+7Ga88WU3dJq67J59"
    "WdOX3dBp6rKb8caX3dBp6rKb8caX3dBp6rKb8caX3dBp6rJ71mVNX3ZDp6nLbsYbX3ZDp6nLbsYbX3ajj01ddjPe+LIbOm2a"
    "maN4171T/vjiLWcdMqIGPpqlPFa4Vxdl3IVemabcQv7YkaceLwtazu+Fv2kdeI/oJD5TnXFdlJEP/lC+bGuyNJ+M/A7yx6Y4"
    "S3PAiPcW/ht+C3K71klGnbuMkQN+aruuNeqg1rzx8zgGo2bwmIOaPwlfHcJfWw64pcvBuvh6eVTqYz6Y+WDmg5k/v7XeGyMO"
    "5rqd2qkO6gSzznMtjuci47n2tJevA9sHMPehdwdl7BsZ+7a6axRxn8Hc587d9C120CdDH8z+gtlfMPsLZn/B7C8Z6+ZHPaWr"
    "o/BGaMkin3yGMlYYZPFa2YWx/ZXjTFndGCsw51bh8xzvSQQH9XUOAk/erZrPnaMMTfDx4pqxWapDhg6d1dechTjWrRHXnNRO"
    "PwtGfKrUtl34ke36XGQ81y7jQc5x0Dxrv8Zv6a/88V6t7XX5EZ5xMONwAXXoCOh0sfh5jrHueGHWCWaddEpfcwqfa7/xeY6x"
    "D/fjF/Jt38DcNzqor3MQeJMw+0tGPZssf5DF2V8w+7vJdJjD/pJTfeFX0r9fdd8nc8hdso2fN48a+PKeyk8L32mM6WyaTGQp"
    "lumMjF9dZs5m4StbBh4o8T2ms8UY+eD/kvN/TRfNJyN/jTAu+LYYI/4r4c34+XOb1klGnZhswb8yxqUkPrv7QLjqTrFdOe89"
    "oPky8KeYV9fgNJeDdTGutZctZj6Y+WDmg5nfMTNcdafYcra3Ux3UCWadPdprHM9FxnPld9SLzi3G3Ie7jLFv5DMx48gsw30G"
    "c5+nCLO/5Mstzv6C2d8UW3+nmA5z2F/ymam/hPtYHnuJKC2X/0b+yYXKWGGZxXEVOu9nyrgKJWMF5vxC/vA8fkrgnCHBQXXO"
    "QeDn6lXz5mHK0AT/RfjdfVoD+BvLAbd0OVd3Uf164V910XXJewYHJ9aZExFHnZ2km7du0+cl7x6s7gMvc06ss24zzs4jvsvi"
    "yx1Dh52vs85z3exuygtOCYw6fyLM5wXzecF8XjCf96Juei2NOJj7RgfVOQeB84TZXzLWyrP8ZRZnf8Hsb57pMAc9Rf1k1JPZ"
    "3L6YGm668UugNdLpzJf1F1rBQ9YozxM+3/hh4XTLuUEUyTcKM2e8MHXA0MEvgc4yfTLj0L/CGDrkmaZDRv5i++z5xjX22cW2"
    "Fnmm1fPO51rz6j8po2bwu5+rzhbjeZYDvtHlQAc5/eQnYOaDmQ9mPpj5PxTmumCui19NZP1g1g9m/WDWP9zysQ/kIRbnvoG5"
    "b8Pts8znvo23tRAnM87+gtlfMPs73vSZw/6SoRMc1HdNcNAXG4KD+li835dyiu0LrmEczDhU+zo3zd0XXNPXuemLDcFB3SwO"
    "/d/uC27q5pzF+EzTJ0OfzurjXPbVhuCybhY/zfTpuG7OfYzPtOci47nY+T5rAn+1Ibigm8WpT0d0c+5gnPpk6NMdfZ1rvtgQ"
    "nNLN4twfuqabcxDj3B8y9oeu6evc9MWG4KA+Fmd/6RrG2V+6pq9zE/TVQbwJJeMmFPysqE4zd/BWFMybUDpomnPQDMcTj2q3"
    "eZNLhv4Tpj/K3MFb3Se2hJtuOmiUc9AMx9BfvCXcdJNxroOfNn0wb6UXbwk33XTQKOegaY4nHw2/Vg59MvTB1AdTH0x9OmiU"
    "c9A0x9Dnr31jf8jYHzD3B8z9AXN/6KBRzkEzHGN/0G32lwz98aY/zdzB/o7PDTfddNA056AZjqHfluN2uOg+tEX/1eS1cjiS"
    "Fw9ShtnPGKzMUSzFNoqBL8c/PrWcM2Uw+OP3Al8qOke2qs45Q5SRD/5EfrI5JVvzycjfvCOOz+qmOWDEh4p+Qn7KW/ep1klG"
    "ne8ZIwf8er2uVbwvXHSn2C6cS/Zp/o+aScv3hYtucDOXg3WRs1h+UmE+mPlg5oOZ/9Tx4aI7xZbzgw6qgzrBrHO1xfFcZDxX"
    "Xmf5SdL2Acx9yMlSxr6RL5f8Fjn65YR88JW2zxm5+q8moU+GPpj9zcgNo3aKrb/gK62/YPaXjHXzo53S1Qn4V3WyGvnoXcpY"
    "oZ3FYdrqSmWYlgxHMGesjIN5FwTuNzM46Njg4CDw+bJTHffqWmDo775XGfrkFV1VZ7XwT7upPnlhmY64Z8rT9vq18pvyQwmY"
    "TsRaYOSjzgXismX1+rzkBWXqPjBy6MRj1m3G2XnEr7U4dMjQYeeRA+a6GK1ZJ5h1JrI1p/sFgfFcLwhzf8DcnxfsYpzM/aGD"
    "sC4dBO4szP6SodnZ8ttZnP3tbL9mTr7S+gtGT1EnGeu2SYumjCu94bvXl3z3+pL/N68vad1MDcVr7kfkS2OfGPWm1lEDP5+j"
    "nCM/K24zxjXoz9OUrxEt8sf4tWXLybNf+SUvlPiXpoM3aXxp+eBfyZdGB/vVZDLyP9ihX0rI+cDi+yX+G/nS2FOvdZJR5zvG"
    "+40L7K0gf9+rdQ78Io7B0NnZSt+9wF/FznZvL8F7GKCDnFz39pKtbeVndotvdW8vqXdvL6l3by/5sUwbXBfMdX/YQXVQJ5h1"
    "jrY4nouM5zq1s375IAfMfbjVGPtGxr6ly/9xn8Hc57HC7C8Z+mMtf5sx+wtmf8eaDnPYX/LC1NtL6qWr3eztFuSVg5Rz7O0W"
    "9fb2kg5DlPF2C/LH9nYL8CZ7uwU5OSg4KN056NveXvK+8Nv21g4ydOisdHPW2+7tJbPd20sQx5tGVoubTre3iJDxXO8Y47N0"
    "HN9egnheE28vYdy/vQQuoA4dAZ2ExXMdr7S3l8x2by9hnXRKujmFz3Waca7j5Le8vYQOSncOAmcLs79k1JNt+SdYnP3NtreX"
    "kNlfMPtLRj3t7Rvp32+5v9wcx+336V8vkV89TRmvKWj9A2WMZnfIwf+l/UI3OU92iDkPCmelB54nOnfb6yzwIg1wnr1Uo16G"
    "nFnZmk9G/g0yhrfI1hww4tl4bYU4ZuanWicZdW4yRg74yKe61rXu5SXXupeXXO9eXgKGPs6iUXtVh8zb7PlwksXnu5eXPOZe"
    "XgKmzgL38pIF7uUlPTuqDuoEs86pFsdzkfFcD8tYzX0Acx+yuyhj38jYtzJ7rQTywSfaPqd3l85bf8nQB7O/6fYL3ehpuv1C"
    "N/lE6y+Y/SXPS728ZOoW/eEGL7cgnztS+Up7ucVU++Xrz25Uxi0oOc9ebgFeKX92shKBe14RHDTSOSj1QhH38pJS9/KSm4Wv"
    "3Ks13OxeXnKze3kJ+LVuqv+ScFa2rkt+pzg4caQ5McteIvKxuGyHvXSEvKZY3bfDXlJCJ460bjPOziOeZ/EpjqHDzo+0znPd"
    "ITnKXRKBUWcVxlt73ir38pIq9/ISMJ836V5eknQvL6GDRjoHpV4Yk6s/yE5xjLUqLX+SxdnfSvslcfKJ1l8weor6yainTXP9"
    "Xvru3SXfvbvku3eXfPfuku/eXfLdu0v+v393SaYN2+GOu7m9rgS7RL76MuWTsHs/U+Yg1nxjGLTBJ8qPEMzJl7Hg6daBD1wa"
    "RedvUp0hw5SRDz4gY0WPXM0nIz9PftxplqM5YMRPEv2F8iPbZrtfJ6NOvDwCjBzwsa261re9ugT5/f8vry7Buv3tdSXM/7ZX"
    "lzD///TqErycgnWCWefIzhpHHhnPtV7GEO4DmPvQNlsZ+0bGvr3QQ/7/ts9g7vNRe10J9MnQB7O/R3uGQftozzBog9lfMPtL"
    "xrr5UUK62kuUuslq5CWLlLFClsXh2fv/pAzPkrECcz6QYXBVSeBlvwkOauEcBH5OfpzDVRDWes5eXdL56SiaKDvYKUd1yNC5"
    "zu7WX3xGGfHF8+UHY3t1Sb8/K+OVIGA6sYU5Efmoc6y4bNdWfV7ysUfVfWDk0In4LLrNODuP+CMW7+YYOux8C+s81z3dXl2C"
    "2k63V5eAf2t3ynguMJ/rgVxl7AMZ+3BRd71Cw75dZK8uwb7RQS2cg8CrhdlfMj672vKzLM7+rrZXl5DZXzD7S0Y9mWnR1Bun"
    "Tbz+2y+5p93e9CV3h/KmL7kZb3zJDZ2mLrkZb3zJfVJ505fcjDe+5IZOU5fcM25v+pIbOk1dcjPe+JIbOk1dcjPe+JIbOk1d"
    "cjPe+JIbOk1dck+7velLbug0dcnNeONLbug0dcnNeONLbvSxqUtuxhtfckOnTTNzFG+5M+Rr4/fyxYfbS/JFJynj38ndazxZ"
    "jsir05S3pkcReYhYmDl/7Ky3oOSeEk+aTueTlZEPPlwvX1E5mk9G/hS8kytHc8CIPyLxJ7fpui/IIQNGfJp84V4sXyejt2r9"
    "ZNQ/3/gR401btYZjuzSOz4LxXOMOiol2h5ttMG+tb+8QbrbBjDeTA4w6YOqM6qRxrAvmukstnnpRizHqvLJLFPG5wHyue/Gz"
    "tu0DmPvQqpsydMjYt9Ie+u8akQ/mPh8SZn/JWPeQ5d9rzP6C2d9DpsMc9peMdfOjO6Srn4nSbvlvZPwPct9hnd9p8aH75Kvg"
    "UuUa2TEyVmDO+cK7Ha+9ODjow5OCg8CtP1PNtiXK0ARPFk7kqA4ZOnTWh+YyxLFuYnscv9BZPwtG/GGp7RFxzeqt+lxkPNd8"
    "453OWdDE63QQf+hS5Qt2aG14HQ3jYMbhDurQKdAZa/HdjnvKuqtlrGCdYNZJp+CzYD7X/ca7HWMfvhDmvoG5b3TQhycFB4Hv"
    "EN7G/hqjnjssf6fFG/rbQzXJDf0VbuivMeppx6+kiWOmXjfquimT8bXU46M4/kY2906xIvmrC5Ufkj+21T9Vxmw2U+axFMts"
    "RsZf/jCno0wEVccHfkB0/mO96rx4kTLywW3xq0O9NJ+M/L7ShIM9NAeM+NOinytfRcc2aJ1k1DlrW5ixU2yz7mzL6SL5KbaZ"
    "GdzM5UAfOf+yfKwFbrNJa+4jXxWMgxm/3eL4bIpNH0z9FJv+zC5hJk+x5Ww1HTwXGc/1TzER9wHMfTiQq4x9I2Pf/pwnk53t"
    "M5j7vFlMwP6SoQ9mf8Hsb4qtv2D2F8z+krFufnS2dLValObJauSXq5SxwoMWx2yW/xtlzGZkrMCcPjILPnVp4OPuDg66yzkI"
    "XPNxHJ+5U9eqsX/qfa/MnJ1lB1v2VB0ydOisu8xZiGNd/OPJx+VL+LQ6ZdQGvka4d6vAyB96r3RD3PH1Rn1e8qxZ6howNOmg"
    "u8xBjNNBqRosPs8xdH4nz8d1wVwX/3iSdYJZJ51ylzmFz7WzlzL2gYx9GH9iFHHfxts/0ca+0UF3OQeBXxNmf8n47GuW/6DF"
    "2V8w+/ua6TCH/SWjnoZJafK40nGTSvOj5dLkMfvjGP/j1eRSEQHfKHzQ4uDJFp/XNooYBzP+qDB1wNBZZZ/FL0eSKyyOzzIO"
    "Rvx6+f+/sF7rIZda/Pw81ScjPsZyUA95ssVXr9d1yRUWT+TpumTGoUkdMHTwHNQnM059coXFqU9mnPpk6DxmmngucqnF+bxk"
    "xPvLf3I/yRUW536SES/K02eDDrnU4uwvebLF2V8y4+wvGTrBQSPMBeD1pwYHDbf4MJF84zTlJTILkrHCcOegEY6hQ9cUOdeA"
    "125VzfqEMjTBdM0I5ybo0DUjnJsQp2uGO9cUOacUOXcgB2sif9Vpylgb64K/n6M1gJGPHNTFfDDzwcwHM58uG+5cVuScVeTc"
    "NNw5aIRjPBddM8K5CXGsyX0Dc9/opiLnpiLnoBGOoUPXDLc4+wtmf+mg4c5BIxxDp23DV1LDHeVHcsLcKsPmcd+LGrjrmcqb"
    "hSuMeY6m2M5R8EEZJJnzuHzb52YGfh//O8kbVGfYWcrIB6/8JI7v7675ZOTP/TSO38vVHDDiNaK/RQbryZu1TjLqvHaHco3x"
    "D7boWkN2hl8GGLIz/DJAwU7NXyTf5AU7w1/6g9NcDtZFzgoZoJm/olP4ZQAw88HMf6lT+GWAlzqFXwZY0Fl1UCeYdXbP0jie"
    "i4znmiZzCPcBzH0YeIIy9o2MfbtCTkLuM5j7fLKchOwvGfpg9vfkE8OclGLrL5j9BbO/ZKybHz0sXd0gSn1kNfK+KcpYobfF"
    "8ZfF7e5Qxl8Wk7ECc3rjf+Dp3MC7bgwOynIOAq/bqJo/u1MZmuCPhR/dpTWAv7EccEuXc1Ou6g+XuaU+V9cl33xjcGKWORFx"
    "1DlSXJa9RZ+XPPlGdR8YOXQiPotuM87OI77Q4n0cQ4edz7LOc90neiiPODcw6syT+YfPC+bzgvm8YD7vKT31L+4RB3Pf6KAs"
    "5yDwDcLsLxlr3WD5vS3O/oLZ3xtMhznoKeono57W/FKaMmnqpCn50QVr9Z67AL+iZ/xuQhl3ou8ZF8j52Ku98gr5KYC8vp3s"
    "n+VsFKYOGDofb1WdCYOVkQ/GT1nQxLEOhiYY66fW66r3s2DogP96quqTER9ySHPy2ivfvU01wWVdVBOMfOR8/yvNX/cj5Q/W"
    "aW3gU0/W2sDIR85L6fo8+CyY+mDqg6mPn8r4XGA+15CTVed3+EUTY+iD8VnGue6L8p9/k9qGD1ZmnWDWCT5XGDkv43OWAz7F"
    "cv5pn4U+ebjFkX+VMWo+u70yaiZDhzlYlzqn2rr50RTZkXflTLldfr4jF0xSzoCzBisfgjuM+8l3KfPByJ9l+fnmDuSDxx2Q"
    "nZJKz75NGRWBy4VfXafrkhk/52TVJyO+80vV+Wu5MnTAe77Uzz5p/IHlgE91OdBBznNHNB/PAkZ+vjHyychHzlb53mY+mPlg"
    "5oOZXz9QO5NvfIrlXPAj1UENYNYJZp1g1vmTH6nOX435vAWXqM7CksB/uEkZn2UcjHjxJboW4mTGof/bksBLLI61GAczfqrp"
    "k6Hzv4rm49Y="
)


@lru_cache(maxsize=1)
def load_hulls() -> dict[str, tuple[list[tuple[np.ndarray, np.ndarray, float]], np.ndarray, float]]:
    """Decode per-link outer polytopes: link -> ([(verts_Nx3, center_3, radius), ...], link_center_3, link_radius)."""
    raw = zlib.decompress(base64.b64decode(_BLOB_B64))
    pos = 0
    (n_links,) = struct.unpack_from("<H", raw, pos)
    pos += 2
    out: dict[str, tuple[list[tuple[np.ndarray, np.ndarray, float]], np.ndarray, float]] = {}
    for _ in range(n_links):
        name_len, n_parts = struct.unpack_from("<BH", raw, pos)
        pos += 3
        name = raw[pos : pos + name_len].decode("ascii")
        pos += name_len
        parts: list[tuple[np.ndarray, np.ndarray, float]] = []
        for _ in range(n_parts):
            (nv,) = struct.unpack_from("<H", raw, pos)
            pos += 2
            nbytes = nv * 3 * 4
            verts = np.frombuffer(raw, dtype="<i4", count=nv * 3, offset=pos).reshape(nv, 3).astype(np.float64) * 1e-3
            pos += nbytes
            ctr = verts.mean(axis=0)
            rad = float(np.linalg.norm(verts - ctr, axis=1).max())
            parts.append((verts, ctr, rad))
        all_v = np.concatenate([p[0] for p in parts], axis=0)
        lo, hi = all_v.min(axis=0), all_v.max(axis=0)
        lctr = (lo + hi) / 2.0
        lrad = float(np.linalg.norm(all_v - lctr, axis=1).max())
        out[name] = (parts, lctr, lrad)
    return out
