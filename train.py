import os
import time
import torch
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.visualizer import Visualizer

if __name__ == '__main__':
    opt = TrainOptions().parse()   # get training options
    dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
    dataset_size = len(dataset)    # get the number of images in the dataset.

    model = create_model(opt)      # create a model given opt.model and other options
    print('The number of training images = %d' % dataset_size)

    visualizer = Visualizer(opt)   # create a visualizer that display/save images and plots
    opt.visualizer = visualizer
    total_iters = 0                # the total number of training iterations

    optimize_time = 0.1
    num_compare = 4  # number of samples to compare in the grid image

    times = []
    for epoch in range(opt.epoch_count, opt.n_epochs + opt.n_epochs_decay + 1):    # outer loop for different epochs; we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>
        epoch_start_time = time.time()  # timer for entire epoch
        iter_data_time = time.time()    # timer for data loading per iteration
        epoch_iter = 0                  # the number of training iterations in current epoch, reset to 0 every epoch
        visualizer.reset()              # reset the visualizer: make sure it saves the results to HTML at least once every epoch

        dataset.set_epoch(epoch)
        save_this_epoch = (epoch == 1 or epoch % opt.save_epoch_freq == 0)
        collected_visuals = []
        for i, data in enumerate(dataset):  # inner loop within one epoch
            iter_start_time = time.time()  # timer for computation per iteration
            if total_iters % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time

            batch_size = data["A"].size(0)
            total_iters += batch_size
            epoch_iter += batch_size
            if len(opt.gpu_ids) > 0:
                torch.cuda.synchronize()
            optimize_start_time = time.time()
            if epoch == opt.epoch_count and i == 0:
                model.data_dependent_initialize(data)
                model.setup(opt)               # regular setup: load and print networks; create schedulers
                model.parallelize()

            model.set_input(data)  # unpack data from dataset and apply preprocessing
            model.optimize_parameters()   # calculate loss functions, get gradients, update network weights
            if len(opt.gpu_ids) > 0:
                torch.cuda.synchronize()
            optimize_time = (time.time() - optimize_start_time) / batch_size * 0.005 + 0.995 * optimize_time

            # only collect visuals on epochs that will be saved
            if save_this_epoch:
                total_iters_in_epoch = len(dataset)
                collect_interval = max(1, total_iters_in_epoch // num_compare)
                if i % collect_interval == 0 and len(collected_visuals) < num_compare:
                    model.compute_visuals()
                    visuals = model.get_current_visuals()
                    collected_visuals.append({k: v.clone() for k, v in visuals.items()})

            if total_iters % opt.print_freq == 0:    # print training losses to console periodically
                losses = model.get_current_losses()
                visualizer.print_current_losses(epoch, epoch_iter, losses, optimize_time, t_data)

            if total_iters % opt.save_latest_freq == 0:   # cache our latest model every <save_latest_freq> iterations
                print('saving the latest model (epoch %d, total_iters %d)' % (epoch, total_iters))
                print(opt.name)  # it's useful to occasionally show the experiment name on console
                save_suffix = 'iter_%d' % total_iters if opt.save_by_iter else 'latest'
                model.save_networks(save_suffix)

            iter_data_time = time.time()

        if save_this_epoch:  # save model and images at epoch 1 and every <save_epoch_freq> epochs
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('latest')
            # save model in per-epoch folder
            epoch_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web', 'images', 'epoch%.3d' % epoch)
            model.save_networks(epoch, save_dir=epoch_dir)
            if collected_visuals:
                visualizer.save_comparison_grid(collected_visuals, epoch)

        if epoch == 1 or epoch % opt.loss_log_freq == 0:    # save losses at epoch 1 and every <loss_log_freq> epochs
            losses = model.get_current_losses()
            visualizer.print_current_losses(epoch, epoch_iter, losses, optimize_time, t_data)

        print('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, opt.n_epochs + opt.n_epochs_decay, time.time() - epoch_start_time))
        model.update_learning_rate()                     # update learning rates at the end of every epoch.
