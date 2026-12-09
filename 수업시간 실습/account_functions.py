"""출처: lecture 2_Python_practice1(코드수정), 10쪽."""

def open_account():
    print("새로운 계좌가 생성되었습니다")


def deposit(balance, money):
    print("입금이 완료되었습니다. 잔액은 {0} 원입니다".format(balance + money))
    return balance + money


def withdraw(balance, money):
    if balance >= money:
        print("출금이 완료되었습니다. 잔액은 {0} 원입니다".format(balance - money))
        return balance - money
    print("출금이 완료되지 않았습니다. 잔액은 {0} 원입니다".format(balance))
    return balance


def withdraw_night(balance, money):
    commission = 100
    if balance >= money + commission:
        remainder = balance - money - commission
        print("출금이 완료되었습니다. 수수료 {0} 원이며, 잔액은 {1} 원입니다".format(
            commission, remainder
        ))
        return commission, remainder
    print("출금이 완료되지 않았습니다. 잔액은 {0} 원입니다".format(balance))
    return balance


if __name__ == "__main__":
    balance = 0
    balance = deposit(balance, 1000)
    balance = withdraw_night(balance, 500)
