from pulseppg.nets.Base_Nets import Base_NetConfig

from pulseppg.data.Base_Dataset import SSLDataConfig

from pulseppg.models.RelCon.RelCon_Model import RelCon_ModelConfig


allpulseppg_expconfigs = {}

allpulseppg_expconfigs["pulseppg"] = RelCon_ModelConfig(
    withinuser_cands=3,
    encoder_dims=[0],

    motifdist_expconfig_key="motifdist",

    data_config=SSLDataConfig(
        data_folder="pulseppg/data/datasets/our_data",
        data_normalizer_path=False,
        data_clipping=False,
    ),

    net_config=Base_NetConfig(
        net_folder="ResNet1D",
        net_file="ResNet1D_Net",
        params = {"in_channels":1,
                  "base_filters": 128,
                  "kernel_size": 11,
                  "stride":2,
                  "groups": 1,
                  "n_block": 12,
                  "finalpool": "max"}
    ),
    epochs = 50, lr=0.0003, batch_size=192, save_epochfreq=1,
    eval_configs = [],
)
