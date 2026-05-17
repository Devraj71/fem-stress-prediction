"""Utilites to read and plot data for a SimuStruct case"""

import os
from typing import Optional

from matplotlib import cm
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd


def plot_geometry(coord_x: np.ndarray,
                  coord_y: np.ndarray,
                  holes_info: Optional[np.ndarray] = None) -> None:
    """Plots the geometry of a plate with or without holes.

    Args:
        coord_x: A 1-dimensional numpy array containing the x-coordinates of all
          points on the 2D mesh.
        coord_y: A 1-dimensional numpy array containing the y-coordinates of all
          points on the 2D mesh.
        holes_info: A 2-dimensional numpy array containing the information of
          the centers and radius of the holes. Each row should have 3 values:
          x-coordinate of the center of the hole, y-coordinate of the center of
          the hole, and the radius of the hole. Default is None if the plate has
          no holes.
    """

    # Create a figure and axes object
    _, axes = plt.subplots(figsize=(5, 10))

    # Calculate the dimensions of the plate
    x_min, x_max = np.min(coord_x), np.max(coord_x)
    y_min, y_max = np.min(coord_y), np.max(coord_y)
    width, height = x_max - x_min, y_max - y_min

    # Add the plate to the plot
    rect = patches.Rectangle((x_min, y_min),
                             width,
                             height,
                             facecolor="lightgray")
    axes.add_patch(rect)

    # Add holes to the plot
    if holes_info is not None:
        for hole_info in holes_info:
            circle = patches.Circle((hole_info[0], hole_info[1]),
                                    hole_info[2],
                                    facecolor="white")
            axes.add_patch(circle)

    # Set the limits of the axes
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(y_min, y_max)

    # Remove the axes
    plt.axis("off")

    # Show the plot
    plt.show()


def plot_mesh(coord_x: np.ndarray, coord_y: np.ndarray,
              elements: np.ndarray) -> None:
    """Plots a triangular mesh.

    Args:
        coord_x: A 1-dimensional numpy array containing the x-coordinates of all
          points on the 2D mesh.
        coord_y: A 1-dimensional numpy array containing the y-coordinates of all
          points on the 2D mesh.
        elements: A 2-dimensional numpy array containing the indices of the 
          points that form each triangle element in the mesh.
    """

    # Create a figure and axes object
    _, axes = plt.subplots(figsize=(5, 10))

    # Add the mesh to the plot
    plt.triplot(coord_x, coord_y, elements)

    # Set the limits of the axes
    x_min, x_max = np.min(coord_x), np.max(coord_x)
    y_min, y_max = np.min(coord_y), np.max(coord_y)
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(y_min, y_max)

    # Remove the axes
    plt.axis("off")

    # Show the plot
    plt.show()


def plot_2d_map(coord_x: np.ndarray,
                coord_y: np.ndarray,
                values: np.ndarray,
                holes_info: Optional[np.ndarray] = None) -> None:
    """Plots a 2D map for a plate with or without holes.

    Args:
        coord_x: A 1-dimensional numpy array containing the x-coordinates of all 
          points on the 2D mesh.
        coord_y: A 1-dimensional numpy array containing the y-coordinates of all 
          points on the 2D mesh.
        values: A 1-dimensional numpy array containing the values to be plotted 
          for all points on the 2D mesh.
        holes_info: A 2-dimensional numpy array containing the information of 
          the centers and radius of the holes. Each row should have 3 values: 
          x-coordinate of the center of the hole, y-coordinate of the center of
          the hole, and the radius of the hole. Default is None if the plate has 
          no holes.
    """

    # Create a figure and axes object
    _, axes = plt.subplots(figsize=(6, 10))

    # Choose the number of levels and color map
    levels = ticker.MaxNLocator(nbins=800).tick_values(values.min(),
                                                       values.max())
    cmap = cm.get_cmap(name="jet", lut=None)

    # Add the stress map to the plot
    contour_set = axes.tricontourf(coord_x,
                                   coord_y,
                                   values,
                                   levels=levels,
                                   cmap=cmap)

    # Add holes to the plot
    if holes_info is not None:
        for hole_info in holes_info:
            circle = patches.Circle((hole_info[0], hole_info[1]),
                                    hole_info[2],
                                    facecolor="white")
            axes.add_patch(circle)

    # Add color bar to the plot
    plt.colorbar(contour_set)

    # Set the limits of the axes
    x_min, x_max = np.min(coord_x), np.max(coord_x)
    y_min, y_max = np.min(coord_y), np.max(coord_y)
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(y_min, y_max)

    # Remove the axes
    plt.axis("off")

    # Show the plot
    plt.show()


class SimuStructCase:
    """A class to read and plot data for a SimuStruct case.

    Args:
        path: A string representing the path to the directory containing 
          the simulation data files.
    """

    def __init__(self, path: str):
        circular_holes_csv = os.path.join(path, "circular_holes.csv")
        self.circular_holes = pd.read_csv(circular_holes_csv,
                                          header=None).values

        mesh_geometry_csv = os.path.join(path, "mesh_geometry.csv")
        self.coords_mesh = pd.read_csv(mesh_geometry_csv, header=None).values

        mesh_topology_csv = os.path.join(path, "mesh_topology.csv")
        self.elements_mesh = pd.read_csv(mesh_topology_csv, header=None).values

        von_mises_stress_csv = os.path.join(path, "von_Mises_stress.csv")
        self.von_mises_stress = pd.read_csv(von_mises_stress_csv,
                                            header=None).values

        self.plate_width = np.max(self.coords_mesh[:, 0]) - np.min(
            self.coords_mesh[:, 0])
        self.plate_height = np.max(self.coords_mesh[:, 1]) - np.min(
            self.coords_mesh[:, 1])

    def plot_geometry(self):
        """Plots the geometry for the SimuStruct case."""
        plot_geometry(self.coords_mesh[:, 0], self.coords_mesh[:, 1],
                      self.circular_holes)

    def plot_mesh(self):
        """Plots the mesh for the SimuStruct case."""
        plot_mesh(self.coords_mesh[:, 0], self.coords_mesh[:, 1],
                  self.elements_mesh)

    def plot_von_mises_stress(self):
        """Plots the von Mises stress for the SimuStruct case."""
        plot_2d_map(self.coords_mesh[:, 0], self.coords_mesh[:, 1],
                    self.von_mises_stress.flatten(), self.circular_holes)
