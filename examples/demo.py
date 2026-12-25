from src.proto_lm import Value, SGD, MultiLayerPerceptron

def main() -> None:
    model = MultiLayerPerceptron(3, [4, 4, 1])
    optimizer = SGD(model.parameters(), lr=0.05)

    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],  # fixed missing comma
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    ys = [2.0, -3.0, -2.0, 3.0]

    for step in range(20):
        # forward pass
        ypred = [model(x) for x in xs]
        loss = sum(((yout - yhat) ** 2 for yout, yhat in zip(ys, ypred)), Value(0.0))

        # backward pass
        optimizer.zero_grad()
        loss.backward()

        # update
        optimizer.step()

        print(f"step {step:2d} | loss = {loss.data:.4f}")

    print("predictions:", [y.data for y in ypred])


if __name__ == "__main__":
    main()