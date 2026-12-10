# from lightning.pytorch.plugins.training_type.ddp import DDPPlugin
# from lightning.pytorch.utilities.cli import LightningCLI
from lightning.pytorch.cli import LightningCLI
from comer.datamodule import LHDatamodule
from comer.lit_comer import LitCoMER

cli = LightningCLI(LitCoMER, LHDatamodule)
