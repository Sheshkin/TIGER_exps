import copy
import os
from pathlib import Path

import torch

from modeling.trainer import MetricCallback, InferenceCallback
from modeling.utils import create_logger, TensorboardWriter, DEVICE

LOGGER = create_logger(name=__name__)


class Trainer:
    def __init__(
            self,
            experiment_name,
            train_dataloader,
            validation_dataloader,
            eval_dataloader,
            model,
            optimizer,
            loss_function,
            ranking_metrics,
            epoch_cnt=None,
            step_cnt=None,
            best_metric=None,
            epochs_threshold=40,
            valid_step=256,
            eval_step=256,
            checkpoint_dir='../checkpoints'
    ):
        self._experiment_name = experiment_name
        self._train_dataloader = train_dataloader
        self._validation_dataloader = validation_dataloader
        self._eval_dataloader = eval_dataloader
        self._model = model
        self._optimizer = optimizer
        self._loss_function = loss_function
        self._epoch_cnt = epoch_cnt
        self._step_cnt = step_cnt
        self._best_metric = best_metric
        self._epochs_threshold = epochs_threshold
        self._ranking_metrics = ranking_metrics
        self._checkpoint_dir = checkpoint_dir
        os.makedirs(self._checkpoint_dir, exist_ok=True)
        self._best_checkpoint_path = f'{self._checkpoint_dir}/{self._experiment_name}_best_state.pth'
        self._final_checkpoint_path = f'{self._checkpoint_dir}/{self._experiment_name}_final_state.pth'

        tensorboard_writer = TensorboardWriter(self._experiment_name)

        self._metric_callback = MetricCallback(tensorboard_writer=tensorboard_writer, on_step=1)

        self._validation_callback = InferenceCallback(
            tensorboard_writer=tensorboard_writer,
            step_name='validation',
            model=model,
            dataloader=validation_dataloader,
            on_step=valid_step,
            metrics=ranking_metrics,
            pred_prefix='predictions',
            labels_prefix='labels'
        )

        self._eval_callback = InferenceCallback(
            tensorboard_writer=tensorboard_writer,
            step_name='eval',
            model=model,
            dataloader=eval_dataloader,
            on_step=eval_step,
            metrics=ranking_metrics,
            pred_prefix='predictions',
            labels_prefix='labels'
        )

    def train(self):
        step_num = 0
        epoch_num = 0
        current_metric = 0
        best_epoch = 0
        best_checkpoint = None

        LOGGER.debug('Start training...')

        max_steps = self._step_cnt if self._step_cnt is not None else 200_000
        while step_num < max_steps:
            if self._epoch_cnt is not None and epoch_num >= self._epoch_cnt:
                LOGGER.debug('Reached configured epoch limit: {}'.format(self._epoch_cnt))
                break

            if best_epoch + self._epochs_threshold < epoch_num:
                LOGGER.debug(
                    'There is no progress during {} epochs. Finish training'.format(self._epochs_threshold))
                break

            LOGGER.debug(f'Start epoch {epoch_num}')
            for batch in self._train_dataloader:
                self._model.train()

                # Move to device
                for key, values in batch.items():
                    batch[key] = values.to(DEVICE)

                # Forward step
                batch.update(self._model(batch))
                loss = self._loss_function(batch)

                # Backward step
                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()

                # Callbacks
                validation_metrics = self._validation_callback(step_num)
                evaluation_metrics = self._eval_callback(step_num)

                # Log metrics
                self._metric_callback(key='loss', value=loss.item(), step_num=step_num, prefix='train')
                for key, value in validation_metrics.items():
                    self._metric_callback(key=key, value=value, step_num=step_num, prefix='validation')
                for key, value in evaluation_metrics.items():
                    self._metric_callback(key=key, value=value, step_num=step_num, prefix='eval')

                # Update best checkpoint
                if self._best_metric is None:  # If no best metric is provided last checkpoint is taken
                    best_checkpoint = copy.deepcopy(self._model.state_dict())
                    best_epoch = epoch_num
                    assert False
                elif (
                    best_checkpoint is None  # If no best checkpoint exists this one is taken
                    or self._best_metric in validation_metrics and current_metric <= validation_metrics[self._best_metric]  # or if metrics improved compared to previous one
                ):
                    print(step_num, validation_metrics[self._best_metric], current_metric, evaluation_metrics[self._best_metric])
                    current_metric = validation_metrics[self._best_metric]
                    best_checkpoint = copy.deepcopy(self._model.state_dict())
                    torch.save(best_checkpoint, self._best_checkpoint_path)
                    LOGGER.debug('Saved best checkpoint as {}'.format(self._best_checkpoint_path))
                    best_epoch = epoch_num

                step_num += 1
                if step_num >= max_steps:
                    break

            epoch_num += 1
        LOGGER.debug('Training procedure has been finished!')
        return best_checkpoint

    def eval(self):
        evaluation_metrics = self._eval_callback(0)
        for key, value in evaluation_metrics.items():
            print(key, value)

    def save(self):
        LOGGER.debug('Saving model...')
        torch.save(self._model.state_dict(), self._final_checkpoint_path)
        LOGGER.debug('Saved model as {}'.format(self._final_checkpoint_path))
        self._cleanup_checkpoints()

    def load(self, checkpoint):
        self._model.load_state_dict(checkpoint)

    def _cleanup_checkpoints(self):
        keep = {
            Path(self._best_checkpoint_path).resolve(),
            Path(self._final_checkpoint_path).resolve(),
        }
        for path in Path(self._checkpoint_dir).glob(f'{self._experiment_name}_*.pth'):
            if path.resolve() not in keep:
                path.unlink()
                LOGGER.debug('Removed old checkpoint {}'.format(path))
