"""Tensor-only Proof-MoE inference with explicit recurrent and hysteresis state."""

from copy import copy, deepcopy

import torch
from torch import nn

from .proof_gate_student_gru_model import hysteresis_gate


class _ActorExport(nn.Module):
    def __init__(self, model, normalizer, encoder, selector):
        super().__init__()
        self.prop_normalizer = deepcopy(normalizer)
        self.prop_encoder = deepcopy(encoder)
        self.head = deepcopy(model.head)
        self.prop_dim = model.obs_group_shapes[model.latent_spec.prop_obs_group][0]
        device = next(self.parameters()).device
        index = selector.meta
        if isinstance(index, slice):
            index = torch.arange(self.prop_dim, device=device)[index]
        self.register_buffer("last_frame", index.to(device=device, dtype=torch.long).clone())

    def _actions(self, prop, features, terrain, gate):
        latest = prop.index_select(-1, self.last_frame)
        return self.head(torch.cat((features, latest, terrain * gate, gate), dim=-1))


class TeacherExport(_ActorExport):
    input_names = ["prop", "heightmap", "mask"]
    output_names = ["actions"]

    def __init__(self, model):
        spec, adapter = model.latent_spec, model.latent_adapter.adapter
        prop, terrain = spec.prop_obs_group, spec.heightmap_obs_group
        super().__init__(model, adapter.obs_normalizers[prop], adapter.encoders[prop], adapter.append_obs)
        self.terrain_normalizer = deepcopy(adapter.obs_normalizers[terrain])
        self.terrain_encoder = deepcopy(adapter.encoders[terrain])
        self.scan_dim = model.obs_group_shapes[terrain][0]

    def get_dummy_inputs(self):
        zeros = next(self.parameters()).new_zeros
        return zeros(1, self.prop_dim), zeros(1, self.scan_dim), zeros(1, 1)

    def forward(self, prop, heightmap, mask):
        prop = self.prop_normalizer(prop)
        terrain = self.terrain_encoder(self.terrain_normalizer(heightmap)).tanh()
        return self._actions(prop, self.prop_encoder(prop), terrain, mask)


class _StudentExport(_ActorExport):
    def __init__(self, model):
        adapter = model.latent_adapter
        super().__init__(model, adapter.prop_normalizer, adapter.prop_encoder, adapter.append_obs)
        self.image_shape = model.obs_group_shapes[adapter.spec.image_obs_group]
        self.image_encoder = deepcopy(adapter.image_encoder)
        self.log_var_head = deepcopy(adapter.log_var_head)
        self.gate = deepcopy(adapter.gate)
        self.thresholds = adapter.spec.gate_threshold_range
        self.log_var_clip = adapter.spec.log_var_clip_range

    def _encode(self, prop, depth_image):
        prop = self.prop_normalizer(prop)
        return prop, self.prop_encoder(prop), self.image_encoder(depth_image)

    def _decode(self, prop, features, image, mu, gate_in):
        log_var = self.log_var_head(torch.cat((mu, image, features), dim=-1)).clamp(*self.log_var_clip)
        score = self.gate(torch.cat((features, log_var, mu), dim=-1)).sigmoid()
        gate = hysteresis_gate(score, gate_in >= 0.5, *self.thresholds).to(dtype=score.dtype)
        return self._actions(prop, features, mu, gate), gate


class StudentExport(_StudentExport):
    input_names = ["prop", "depth_image", "hidden_in", "gate_in"]
    output_names = ["actions", "hidden_out", "gate_out"]

    def __init__(self, model):
        super().__init__(model)
        self.memory = deepcopy(model.latent_adapter.rnn.rnn)

    def get_dummy_inputs(self):
        zeros = next(self.parameters()).new_zeros
        hidden = zeros(self.memory.num_layers, 1, self.memory.hidden_size)
        return zeros(1, self.prop_dim), zeros(1, *self.image_shape), hidden, zeros(1, 1)

    def forward(self, prop, depth_image, hidden_in, gate_in):
        prop, features, image = self._encode(prop, depth_image)
        seq, hidden_out = self.memory(torch.cat((features, image), dim=-1).unsqueeze(0), hidden_in)
        actions, gate = self._decode(prop, features, image, seq[0], gate_in)
        return actions, hidden_out, gate


class RssmStudentExport(_StudentExport):
    input_names = ["prop", "depth_image", "deter_in", "stoch_in", "gate_in"]
    output_names = ["actions", "deter_out", "stoch_out", "gate_out"]

    def __init__(self, model):
        super().__init__(model)
        # The rollout may still hold non-leaf tensors. Export only the transition.
        memory = copy(model.latent_adapter.rnn)
        memory.hidden_state = None
        self.memory = deepcopy(memory)

    def get_dummy_inputs(self):
        zeros = next(self.parameters()).new_zeros
        deter, stoch = zeros(1, self.memory.deter_dim), zeros(1, self.memory.stoch_dim)
        return zeros(1, self.prop_dim), zeros(1, *self.image_shape), deter, stoch, zeros(1, 1)

    def forward(self, prop, depth_image, deter_in, stoch_in, gate_in):
        prop, features, image = self._encode(prop, depth_image)
        mu, deter, stoch = self.memory.step(torch.cat((features, image), dim=-1), deter_in, stoch_in)
        actions, gate = self._decode(prop, features, image, mu, gate_in)
        return actions, deter, stoch, gate
