import torch


def train_one_epoch(
    model,
    data_loader,
    criterion,
    optimizer,
    device,
):
    """
    Train the model for one complete epoch.

    Returns:
        Average training loss and accuracy.
    """

    model.train()

    # Keep frozen feature extractors in evaluation mode.
    if hasattr(model, "freeze_backbone") and model.freeze_backbone:
        model.features.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in data_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients from the previous batch.
        optimizer.zero_grad(set_to_none=True)

        # Forward pass: generate predictions.
        outputs = model(images)

        # Calculate prediction error.
        loss = criterion(outputs, labels)

        # Backward pass: calculate gradients.
        loss.backward()

        # Update trainable model parameters.
        optimizer.step()

        # Track loss and correct predictions.
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct_predictions += (predictions == labels).sum().item()

        total_samples += batch_size

    average_loss = running_loss / total_samples
    accuracy = correct_predictions / total_samples

    return {
        "loss": average_loss,
        "accuracy": accuracy,
    }


def validate_one_epoch(
    model,
    data_loader,
    criterion,
    device,
):
    """
    Evaluate the model on the validation dataset.

    Does not update model parameters.
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    all_predictions = []
    all_labels = []

    # Disable gradient calculations during validation.
    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Generate predictions.
            outputs = model(images)

            # Calculate validation loss.
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct_predictions += (predictions == labels).sum().item()

            total_samples += batch_size

            # Store predictions and actual labels.
            all_predictions.extend(predictions.cpu().tolist())

            all_labels.extend(labels.cpu().tolist())

    average_loss = running_loss / total_samples
    accuracy = correct_predictions / total_samples

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "predictions": all_predictions,
        "labels": all_labels,
    }