#pragma once

#include "VectorFunctions_AVX2.hpp"

#ifdef X64_SIMD_AVAILABLE

class VectorFunctions_AVX512 : public VectorFunctions_AVX2
{
  virtual void Copy(
    float* dst,
    const float* src,
    size_t num_floats
  ) override;

  virtual void Zero(
    float* dst,
    size_t num_floats
  ) override;

  virtual void MatVec(
    const float* x,
    const float* matrix,
    size_t rows,
    size_t len,
    float* out
  ) override;

  virtual void NormalizeThenActivate_Sigmoid(
    size_t array_length,
    float* to_be_normalized_values,
    float* activations_out,
    float* gamma,
    float* beta,
    float rms_scale
  ) override;

  virtual void NormalizeThenActivate_Tanh(
    size_t array_length,
    float* to_be_normalized_values,
    float* activations_out,
    float* gamma,
    float* beta,
    float rms_scale
  ) override;

  virtual void AccumulateLstmGradients(
    size_t hidden_size,
    size_t concatenated_hidden_size,
    size_t vocabulary_size,
    size_t layer_id,
    float* error_on_output,
    float* hidden_gradient_accumulator,
    float* output_weights
  ) override;

  virtual void AccumulateLstmLayerGradients(
    size_t hidden_size,
    size_t timestep_offset,
    float* gradient_from_next_timestep,
    float* hidden_gradient_accumulator,
    float* tanh_state,
    float* forget_gate_activations,
    float* cell_candidate_activations,
    float* output_gate_activations,
    float* output_gate_gradients,
    float* cell_state_gradient,
    float* cell_candidate_gradients,
    float* forget_gate_gradients,
    float* last_cell_state
  ) override;

  virtual void BackpropagateErrors(
    size_t len,
    size_t base_offset,
    size_t component_input_dim,
    float* weights,
    float* pre_activation_gradients,
    float* grad_store
  ) override;

  virtual void AccumulateLayerGradients(
    const size_t hidden_size,
    const size_t vocabulary_size,
    const size_t component_input_dim,
    const float* input,
    const float* pre_activation_gradients,
    float* embedding_ptr,
    float* weight_gradients
  ) override;

  virtual void AccumulateOutputLayerGradients(
    size_t previous_output_offset,
    float* error_on_output,
    float* output_weight_gradients,
    float* output_bias_gradients,
    const float* hidden_ptr,
    const size_t vocabulary_size,
    const size_t concatenated_hidden_size,
    const size_t input_symbol
  ) override;
};

#endif
