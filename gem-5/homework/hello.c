// 一个用于在 gem5 SE 模式下运行的示例程序
// 编译: gcc hello.c -o hello -static   (x86 上务必加 -static)
#include <stdio.h>

int main(void) {
    printf("Hello gem5 from my own program!\n");
    long sum = 0;
    for (long i = 0; i < 100000; i++) {
        sum += i;
    }
    printf("sum = %ld\n", sum);
    return 0;
}
