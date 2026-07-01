# 1. Inferencia del teacher (sin gradientes)
with torch.no_grad():
    teacher_logits = teacher_model(input_ids).logits

# 2. Inferencia del student (sí necesita gradientes)
student_logits = student_model(input_ids).logits

# 3. Pérdida de destilación con temperature scaling
distill_loss = kl_divergence(
    log_softmax(student_logits / T),
    softmax(teacher_logits / T)
) * (T ** 2)